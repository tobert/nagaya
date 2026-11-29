use half::bf16;

pub struct Bounds<const D: usize> {
    low: [bf16; D],
    high: [bf16; D],
}

impl<const D: usize> Bounds<D> {
    pub fn for_page(rows: &[[bf16; D]]) -> Self {
        let mut low = rows[0];
        let mut high = rows[0];
        for row in &rows[1..] {
            for (i, &value) in row.iter().enumerate() {
                low[i] = low[i].min(value);
                high[i] = high[i].max(value);
            }
        }
        Self { low, high }
    }

    pub fn score(&self, query: &[f32; D]) -> f32 {
        query
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let edge = if q < 0.0 { self.low[i] } else { self.high[i] };
                q * edge.to_f32()
            })
            .sum()
    }
}
