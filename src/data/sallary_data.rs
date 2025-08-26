use burn::{
    prelude::Backend,
    tensor::{Tensor, TensorData},
};

use rand::thread_rng;
use serde::{Deserialize, Serialize};

// Данные о сотруднике - только стаж и зарплата
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmployeeData {
    pub years_experience: f32,
    pub salary: f32,
}

// Батч для обучения
#[derive(Clone)]
pub struct ExperienceBatch<B: Backend> {
    pub experience: Tensor<B, 2>, // [batch_size, 1]
    pub salary: Tensor<B, 2>,     // [batch_size, 1]
}

// Генератор данных
pub struct ExperienceDataset {
    pub data: Vec<EmployeeData>,
}

impl ExperienceDataset {
    pub fn generate_realistic_data() -> Self {
        use rand::prelude::*;
        let mut rng = thread_rng();
        let mut data = Vec::new();

        for _ in 0..500 {
            let experience = rng.gen_range(0.0..25.0);

            // Реалистичная формула зависимости зарплаты от стажа
            let base_salary = 35000.0;

            // Нелинейная зависимость: сначала быстрый рост, потом замедление
            let experience_factor = if experience < 2.0 {
                // Первые 2 года: медленный рост
                experience * 8000.0
            } else if experience < 5.0 {
                // 2-5 лет: быстрый рост
                16000.0 + (experience - 2.0) * 15000.0
            } else if experience < 10.0 {
                // 5-10 лет: умеренный рост
                61000.0 + (experience - 5.0) * 10000.0
            } else {
                // 10+ лет: медленный рост (плато)
                111000.0 + (experience - 10.0) * 5000.0
            };

            // Добавляем случайность ±10%
            let noise_factor = rng.gen_range(0.9..1.1);
            let salary = (base_salary + experience_factor) * noise_factor;

            data.push(EmployeeData {
                years_experience: experience,
                salary: salary.max(30000.0), // Минимальная зарплата
            });
        }

        // Сортируем по стажу для наглядности
        data.sort_by(|a, b| a.years_experience.partial_cmp(&b.years_experience).unwrap());

        Self { data }
    }

    // Создание батчей
    pub fn create_batches<B: Backend>(
        &self,
        batch_size: usize,
        device: &B::Device,
    ) -> Vec<ExperienceBatch<B>> {
        let mut batches = Vec::new();

        for chunk in self.data.chunks(batch_size) {
            let experience_values: Vec<f32> =
                chunk.iter().map(|emp| emp.years_experience).collect();

            let salary_values: Vec<f32> = chunk.iter().map(|emp| emp.salary).collect();

            let experience_tensor = Tensor::<B, 2>::from_data(
                TensorData::new(experience_values, [chunk.len(), 1]),
                device,
            );

            let salary_tensor =
                Tensor::<B, 2>::from_data(TensorData::new(salary_values, [chunk.len(), 1]), device);

            batches.push(ExperienceBatch {
                experience: experience_tensor,
                salary: salary_tensor,
            });
        }

        batches
    }

    // Статистика данных
    pub fn print_stats(&self) {
        let min_exp = self
            .data
            .iter()
            .map(|d| d.years_experience)
            .fold(f32::INFINITY, f32::min);
        let max_exp = self
            .data
            .iter()
            .map(|d| d.years_experience)
            .fold(f32::NEG_INFINITY, f32::max);
        let avg_exp =
            self.data.iter().map(|d| d.years_experience).sum::<f32>() / self.data.len() as f32;

        let min_sal = self
            .data
            .iter()
            .map(|d| d.salary)
            .fold(f32::INFINITY, f32::min);
        let max_sal = self
            .data
            .iter()
            .map(|d| d.salary)
            .fold(f32::NEG_INFINITY, f32::max);
        let avg_sal = self.data.iter().map(|d| d.salary).sum::<f32>() / self.data.len() as f32;

        println!("=== Статистика данных ===");
        println!(
            "Стаж: {:.1} - {:.1} лет (среднее: {:.1})",
            min_exp, max_exp, avg_exp
        );
        println!(
            "Зарплата: {:.0} - {:.0} руб (среднее: {:.0})",
            min_sal, max_sal, avg_sal
        );
    }
}
