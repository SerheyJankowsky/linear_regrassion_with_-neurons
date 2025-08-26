pub struct Normilizing {}

impl Normilizing {
    pub fn new() -> Self {
        Self {}
    }
}

impl Normilizing {
    /// Нормализация нужна, чтобы привести данные к одному масштабу:
    /// x_norm = (x - mean) / std
    pub fn normalize(&self, x: &Vec<f32>) -> (Vec<f32>, f32, f32) {
        let mean = x.iter().sum::<f32>() / x.len() as f32; // среднее значение
        let std = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32).sqrt(); // стандартное отклонение
        let normalized = x.iter().map(|v| (v - mean) / std).collect::<Vec<f32>>();
        (normalized, mean, std)
    }

    /// Обратное преобразование:
    /// y = y_norm * std + mean
    pub fn denormalize(&self, x_norm: f32, mean: f32, std: f32) -> f32 {
        x_norm * std + mean
    }
}
