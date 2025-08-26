use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    optim::{AdamConfig, Optimizer},
    tensor::{
        Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
    train::{RegressionOutput, TrainOutput, TrainStep, ValidStep},
};

use crate::data::{ExperienceBatch, ExperienceDataset};

#[derive(Debug, Clone)]
pub struct SalaryModelConfig {
    pub hidden_size: usize,
}

#[derive(Module, Debug)]
pub struct SalaryModel<B: Backend> {
    // Входной слой (только стаж)
    layer1: Linear<B>,
    // Скрытый слой для нелинейности
    layer2: Linear<B>,
    // Выходной слой (предсказание зарплаты)
    output: Linear<B>,
    // активатор ReLU
    activation: Relu,
}

impl SalaryModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> SalaryModel<B> {
        SalaryModel {
            layer1: LinearConfig::new(1, self.hidden_size).init(device), // 1 вход - стаж
            layer2: LinearConfig::new(self.hidden_size, self.hidden_size).init(device), // скрытый слой
            output: LinearConfig::new(self.hidden_size, 1).init(device), // 1 выход - зарплата
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> SalaryModel<B> {
    // Прямой проход: стаж → зарплата
    pub fn forward(&self, experience: Tensor<B, 2>) -> Tensor<B, 2> {
        // Первый слой с активацией
        let x = self.layer1.forward(experience);
        let x = self.activation.forward(x);

        // Скрытый слой для изучения нелинейных зависимостей
        let x = self.layer2.forward(x);
        let x = self.activation.forward(x);

        // Выходной слой (без активации для регрессии)
        self.output.forward(x)
    }

    // Предсказание зарплаты по стажу
    pub fn predict_salary(&self, years_experience: f32, device: &B::Device) -> f32 {
        let experience_tensor =
            Tensor::<B, 2>::from_data(TensorData::new(vec![years_experience], [1, 1]), device);

        let prediction = self.forward(experience_tensor);
        // Используем into_data() вместо to_data().value
        let data = prediction.into_data();
        data.as_slice::<f32>().unwrap()[0]
    }
}

// Реализация обучения
impl<B: AutodiffBackend> TrainStep<ExperienceBatch<B>, RegressionOutput<B>> for SalaryModel<B> {
    fn step(&self, batch: ExperienceBatch<B>) -> TrainOutput<RegressionOutput<B>> {
        let item = self.forward_regression(batch.experience, batch.salary);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<ExperienceBatch<B>, RegressionOutput<B>> for SalaryModel<B> {
    fn step(&self, batch: ExperienceBatch<B>) -> RegressionOutput<B> {
        self.forward_regression(batch.experience, batch.salary)
    }
}

impl<B: Backend> SalaryModel<B> {
    pub fn forward_regression(
        &self,
        experience: Tensor<B, 2>,
        targets: Tensor<B, 2>,
    ) -> RegressionOutput<B> {
        let predictions = self.forward(experience);

        // MSE loss для регрессии
        let loss = burn::nn::loss::MseLoss::new().forward(
            predictions.clone(),
            targets.clone(),
            burn::nn::loss::Reduction::Mean,
        );

        RegressionOutput::new(loss, predictions, targets)
    }
}

// Функция обучения модели
pub fn train_model<B: AutodiffBackend>(
    mut model: SalaryModel<B>,
    dataset: &ExperienceDataset,
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    device: &B::Device,
) -> SalaryModel<B>
where
    B::FloatTensorPrimitive: Send + Sync,
{
    println!("=== Начинаем обучение модели ===");

    // Создаем оптимизатор Adam
    let mut optimizer = AdamConfig::new().init();

    // Разбиваем данные на тренировочные батчи
    let train_batches = dataset.create_batches(batch_size, device);
    println!(
        "Создано {} батчей размером {}",
        train_batches.len(),
        batch_size
    );

    // Цикл обучения
    for epoch in 1..=epochs {
        let mut total_loss = 0.0;
        let mut batch_count = 0;

        for batch in &train_batches {
            // Выполняем шаг обучения
            let train_output = <SalaryModel<B> as TrainStep<
                ExperienceBatch<B>,
                RegressionOutput<B>,
            >>::step(&model, batch.clone());

            // Обновляем веса модели через оптимизатор
            model = optimizer.step(learning_rate, model, train_output.grads);

            // Накапливаем loss для статистики
            let loss_value = train_output
                .item
                .loss
                .clone()
                .into_data()
                .as_slice::<f32>()
                .unwrap()[0];
            total_loss += loss_value;
            batch_count += 1;
        }

        let avg_loss = total_loss / batch_count as f32;

        // Выводим прогресс каждые 10 эпох
        if epoch % 10 == 0 || epoch == 1 {
            println!("Эпоха {}: средний loss = {:.2}", epoch, avg_loss);
        }
        if avg_loss < 1e-5 {
            println!("Достигнута высокая точность, прекращаем обучение.");
            break;
        }
    }

    println!("Обучение завершено!");
    model
}

// Функция для оценки качества модели
pub fn evaluate_model<B: Backend>(
    model: &SalaryModel<B>,
    dataset: &ExperienceDataset,
    device: &B::Device,
) {
    println!("\n=== Оценка качества модели ===");

    let mut total_error = 0.0;
    let mut max_error = 0.0;
    let test_samples = 50; // Тестируем на 50 случайных примерах

    for (i, employee) in dataset
        .data
        .iter()
        .step_by(dataset.data.len() / test_samples)
        .enumerate()
    {
        if i >= test_samples {
            break;
        }

        let predicted = model.predict_salary(employee.years_experience, device);
        let actual = employee.salary;
        let error = (predicted - actual).abs();
        let relative_error = error / actual * 100.0;

        total_error += relative_error;
        if relative_error > max_error {
            max_error = relative_error;
        }

        // Показываем несколько примеров
        if i < 5 {
            println!(
                "Стаж: {:.1} лет | Реальная: {:.0} руб | Предсказание: {:.0} руб | Ошибка: {:.1}%",
                employee.years_experience, actual, predicted, relative_error
            );
        }
    }

    let avg_error = total_error / test_samples as f32;
    println!("Средняя ошибка: {:.1}%", avg_error);
    println!("Максимальная ошибка: {:.1}%", max_error);
}
