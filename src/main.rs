mod da;
mod data;
mod model;

use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use data::ExperienceDataset;
use model::{SalaryModel, SalaryModelConfig, evaluate_model, train_model};

// Используем Autodiff backend для всего
type B = Autodiff<NdArray>;

const EPOCHS: usize = 500;
const BATCH_SIZE: usize = 16;
const LEARNING_RATE: f64 = 0.001;
const HIDDEN_SIZE: usize = 32;

// Структура для хранения параметров нормализации (Min-Max)
#[derive(Debug, Clone)]
pub struct NormalizationParams {
    pub experience_min: f32,
    pub experience_max: f32,
    pub salary_min: f32,
    pub salary_max: f32,
}

// Функция для Min-Max нормализации (диапазон 0-1)
fn normalize_minmax(values: &[f32]) -> (Vec<f32>, f32, f32) {
    let min_val = values.iter().fold(f32::INFINITY, |a, &b| a.min(b));
    let max_val = values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

    let range = max_val - min_val;
    let normalized = if range > 0.0 {
        values.iter().map(|&v| (v - min_val) / range).collect()
    } else {
        vec![0.5; values.len()] // Если все значения одинаковые
    };

    (normalized, min_val, max_val)
}

// Функция для обратной Min-Max денормализации
fn denormalize_minmax(normalized_val: f32, min_val: f32, max_val: f32) -> f32 {
    normalized_val * (max_val - min_val) + min_val
}

// Функция для создания нормализованного датасета с Min-Max нормализацией
fn create_normalized_dataset(
    dataset: &ExperienceDataset,
) -> (ExperienceDataset, NormalizationParams) {
    // Извлекаем данные для нормализации
    let experiences: Vec<f32> = dataset
        .data
        .iter()
        .map(|emp| emp.years_experience)
        .collect();
    let salaries: Vec<f32> = dataset.data.iter().map(|emp| emp.salary).collect();

    // Применяем Min-Max нормализацию
    let (norm_experiences, exp_min, exp_max) = normalize_minmax(&experiences);
    let (norm_salaries, sal_min, sal_max) = normalize_minmax(&salaries);

    // Создаем новый датасет с нормализованными данными
    let normalized_data: Vec<data::EmployeeData> = norm_experiences
        .iter()
        .zip(norm_salaries.iter())
        .map(|(&exp, &sal)| data::EmployeeData {
            years_experience: exp,
            salary: sal,
        })
        .collect();

    let normalized_dataset = ExperienceDataset {
        data: normalized_data,
    };

    let norm_params = NormalizationParams {
        experience_min: exp_min,
        experience_max: exp_max,
        salary_min: sal_min,
        salary_max: sal_max,
    };

    println!("Параметры Min-Max нормализации:");
    println!("  Стаж - мин: {:.2}, макс: {:.2}", exp_min, exp_max);
    println!("  Зарплата - мин: {:.2}, макс: {:.2}", sal_min, sal_max);

    (normalized_dataset, norm_params)
}

// Функция для предсказания с нормализацией
// Функция для предсказания с Min-Max нормализацией
fn predict_salary_normalized(
    model: &SalaryModel<B>,
    years_experience: f32,
    norm_params: &NormalizationParams,
    device: &<B as burn::tensor::backend::Backend>::Device,
) -> f32 {
    // Нормализуем входной стаж (Min-Max)
    let normalized_experience = (years_experience - norm_params.experience_min)
        / (norm_params.experience_max - norm_params.experience_min);

    // Получаем нормализованное предсказание
    let normalized_prediction = model.predict_salary(normalized_experience, device);

    // Денормализуем предсказание зарплаты (Min-Max)
    denormalize_minmax(
        normalized_prediction,
        norm_params.salary_min,
        norm_params.salary_max,
    )
}

fn main() {
    println!("=== Система предсказания зарплаты с Min-Max нормализацией ===");

    // Создаем устройство
    let device = Default::default();

    // Генерируем данные
    println!("Генерируем реалистичные данные...");
    let original_dataset = ExperienceDataset::generate_realistic_data();
    original_dataset.print_stats();

    // Применяем Min-Max нормализацию (0-1 диапазон)
    println!("\n=== Применяем Min-Max нормализацию ===");
    let (normalized_dataset, norm_params) = create_normalized_dataset(&original_dataset);

    // Создаем конфигурацию модели
    let config = SalaryModelConfig {
        hidden_size: HIDDEN_SIZE,
    };

    // Инициализируем модель
    let model: SalaryModel<B> = config.init(&device);
    println!("Модель создана с {} скрытыми нейронами", HIDDEN_SIZE);
    println!(
        "Параметры обучения: {} эпох, lr={}, batch_size={}",
        EPOCHS, LEARNING_RATE, BATCH_SIZE
    );

    // Обучаем модель на нормализованных данных
    println!("\n=== Начинаем обучение на нормализованных данных ===");
    // Обучаем модель на нормализованных данных
    println!("\n=== Начинаем обучение на нормализованных данных ===");
    let trained_model = train_model(
        model,
        &normalized_dataset,
        EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
        &device,
    );

    // Используем обученную модель
    let inference_model = trained_model;

    // Оцениваем модель на нормализованных данных
    println!("\n=== Оценка модели (на нормализованных данных) ===");
    evaluate_model(&inference_model, &normalized_dataset, &device);

    // Делаем несколько предсказаний с денормализацией
    println!("\n=== Примеры предсказаний (с денормализацией) ===");

    let test_experiences = vec![1.0, 3.0, 5.0, 10.0, 15.0, 20.0];

    for years in test_experiences {
        let predicted_salary =
            predict_salary_normalized(&inference_model, years, &norm_params, &device);
        println!(
            "Стаж: {} лет → Предсказанная зарплата: ${:.0}",
            years, predicted_salary
        );
    }

    // Сравнение с реальными данными
    println!("\n=== Сравнение с реальными примерами ===");

    // Берем несколько примеров из оригинального датасета
    for (i, data) in original_dataset.data.iter().take(10).enumerate() {
        let predicted = predict_salary_normalized(
            &inference_model,
            data.years_experience,
            &norm_params,
            &device,
        );
        let actual = data.salary;
        let error = ((predicted - actual) / actual * 100.0).abs();

        println!(
            "Пример {}: Стаж: {:.1} лет, Реальная: ${:.0}, Предсказанная: ${:.0}, Ошибка: {:.1}%",
            i + 1,
            data.years_experience,
            actual,
            predicted,
            error
        );
    }

    // Дополнительная статистика
    println!("\n=== Статистика точности ===");
    let mut total_error = 0.0;
    let mut count = 0;

    for data in original_dataset.data.iter().take(50) {
        let predicted = predict_salary_normalized(
            &inference_model,
            data.years_experience,
            &norm_params,
            &device,
        );
        let actual = data.salary;
        let error = ((predicted - actual) / actual * 100.0).abs();
        total_error += error;
        count += 1;
    }

    let avg_error = total_error / count as f32;
    println!("Средняя ошибка на {} примерах: {:.2}%", count, avg_error);
}
