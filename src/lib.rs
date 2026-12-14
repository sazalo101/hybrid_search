use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, Schema, Value, STORED, TEXT};
use tantivy::{doc, Index, IndexWriter, TantivyDocument};

fn quantize_i8(vec: &[f32]) -> (f32, Vec<i8>) {
    let max_abs = vec.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs == 0.0 {
        return (1.0, vec![0; vec.len()]);
    }
    let scale = max_abs / 127.0;
    let q = vec
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x as i32) * (y as i32)).sum()
}

struct StoredVec {
    id: u64,
    scale: f32,
    data: Vec<i8>,
}

#[pyclass]
pub struct HybridIndex {
    index: Index,
    writer: IndexWriter,
    id_field: Field,
    body_field: Field,
    vectors: Vec<StoredVec>,
}

#[pymethods]
impl HybridIndex {
    #[new]
    fn new() -> PyResult<Self> {
        let mut builder = Schema::builder();
        let id_field = builder.add_u64_field("id", STORED);
        let body_field = builder.add_text_field("body", TEXT);
        let schema = builder.build();

        let index = Index::create_in_ram(schema);
        let writer = index
            .writer(15_000_000)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        Ok(Self {
            index,
            writer,
            id_field,
            body_field,
            vectors: Vec::new(),
        })
    }

    fn add(&mut self, doc_id: u64, text: &str, embedding: Vec<f32>) -> PyResult<()> {
        self.writer
            .add_document(doc!(self.id_field => doc_id, self.body_field => text))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let (scale, data) = quantize_i8(&embedding);
        self.vectors.push(StoredVec { id: doc_id, scale, data });
        Ok(())
    }

    fn commit(&mut self) -> PyResult<()> {
        self.writer
            .commit()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (query_text, query_embedding, top_k = 5))]
    fn search(
        &self,
        query_text: &str,
        query_embedding: Vec<f32>,
        top_k: usize,
    ) -> PyResult<Vec<(u64, f64)>> {
        let k_fetch = (top_k * 4).max(20);
        let mut rrf_scores: HashMap<u64, f64> = HashMap::new();

        // 1. BM25 keyword search via Tantivy
        let reader = self
            .index
            .reader()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let searcher = reader.searcher();
        let parser = QueryParser::for_index(&self.index, vec![self.body_field]);
        if let Ok(query) = parser.parse_query(query_text) {
            let bm25_hits = searcher
                .search(&query, &TopDocs::with_limit(k_fetch))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

            for (rank, (_score, addr)) in bm25_hits.into_iter().enumerate() {
                if let Ok(d) = searcher.doc::<TantivyDocument>(addr) {
                    if let Some(doc_id) = d.get_first(self.id_field).and_then(|v| v.as_u64()) {
                        *rrf_scores.entry(doc_id).or_insert(0.0) += 1.0 / (60.0 + (rank + 1) as f64);
                    }
                }
            }
        }

        // 2. Quantized i8 vector search
        let (q_scale, q_vec) = quantize_i8(&query_embedding);
        let mut vec_hits: Vec<(u64, f32)> = self
            .vectors
            .iter()
            .map(|v| (v.id, (dot_i8(&q_vec, &v.data) as f32) * q_scale * v.scale))
            .collect();
        vec_hits.sort_by(|a, b| b.1.total_cmp(&a.1));

        for (rank, (doc_id, _score)) in vec_hits.into_iter().take(k_fetch).enumerate() {
            *rrf_scores.entry(doc_id).or_insert(0.0) += 1.0 / (60.0 + (rank + 1) as f64);
        }

        // 3. Sort fused Reciprocal Rank Fusion scores
        let mut results: Vec<(u64, f64)> = rrf_scores.into_iter().collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1));
        results.truncate(top_k);
        Ok(results)
    }
}

#[pymodule]
fn hybrid_search(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HybridIndex>()?;
    Ok(())
}
