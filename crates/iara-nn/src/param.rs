//! Trainable parameter: weight tensor + gradient + Adam optimizer state.

use iara_tensor::{DType, Tensor};

/// A named trainable parameter with weight, gradient, and Adam moments (m, v).
pub struct Param {
    /// Human-readable name (e.g. "attn.q_proj.weight").
    name: String,
    /// Weight tensor on the device.
    weight: Tensor,
    /// Gradient tensor (same shape as weight), accumulated during backward.
    grad: Tensor,
    /// Adam first moment (mean of gradients).
    m: Tensor,
    /// Adam second moment (mean of squared gradients).
    v: Tensor,
}

impl Param {
    /// Create a new parameter with zero-initialized weight, gradient, and moments.
    pub fn new(name: impl Into<String>, shape: &[usize], dtype: DType) -> Self {
        let name = name.into();
        let weight = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::new({name}): weight alloc failed: {e}"));
        let grad = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::new({name}): grad alloc failed: {e}"));
        let m = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::new({name}): m alloc failed: {e}"));
        let v = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::new({name}): v alloc failed: {e}"));
        Self { name, weight, grad, m, v }
    }

    /// Create a parameter initialized from host f32 data.
    pub fn from_f32(name: impl Into<String>, shape: &[usize], data: &[f32]) -> Self {
        let name = name.into();
        let weight = Tensor::from_host_f32(data, shape)
            .unwrap_or_else(|e| panic!("Param::from_f32({name}): weight upload failed: {e}"));
        let grad = Tensor::zeros(shape, DType::F32)
            .unwrap_or_else(|e| panic!("Param::from_f32({name}): grad alloc failed: {e}"));
        let m = Tensor::zeros(shape, DType::F32)
            .unwrap_or_else(|e| panic!("Param::from_f32({name}): m alloc failed: {e}"));
        let v = Tensor::zeros(shape, DType::F32)
            .unwrap_or_else(|e| panic!("Param::from_f32({name}): v alloc failed: {e}"));
        Self { name, weight, grad, m, v }
    }

    /// Create a new parameter with ones-initialized weight (for norm layers).
    pub fn ones(name: impl Into<String>, shape: &[usize], dtype: DType) -> Self {
        let name = name.into();
        let n: usize = shape.iter().product();
        let ones_data = vec![1.0f32; n];
        let weight = Tensor::from_host_f32(&ones_data, shape)
            .unwrap_or_else(|e| panic!("Param::ones({name}): weight upload failed: {e}"));
        let grad = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::ones({name}): grad alloc failed: {e}"));
        let m = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::ones({name}): m alloc failed: {e}"));
        let v = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::ones({name}): v alloc failed: {e}"));
        Self { name, weight, grad, m, v }
    }

    /// Create an inference-only parameter (no grad/m/v allocation to save VRAM).
    /// Grad, m, v are 1-element dummies. Do NOT use for training.
    pub fn inference_only(name: impl Into<String>, shape: &[usize], dtype: DType) -> Self {
        let name = name.into();
        let weight = Tensor::zeros(shape, dtype)
            .unwrap_or_else(|e| panic!("Param::inference_only({name}): weight alloc failed: {e}"));
        let dummy = &[1usize];
        let grad = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::inference_only({name}): grad dummy failed: {e}"));
        let m = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::inference_only({name}): m dummy failed: {e}"));
        let v = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::inference_only({name}): v dummy failed: {e}"));
        Self { name, weight, grad, m, v }
    }

    /// Create an inference-only parameter initialized with ones (for norm layers).
    pub fn ones_inference_only(name: impl Into<String>, shape: &[usize], dtype: DType) -> Self {
        let name = name.into();
        let n: usize = shape.iter().product();
        let ones_data = vec![1.0f32; n];
        let weight = Tensor::from_host_f32(&ones_data, shape)
            .unwrap_or_else(|e| panic!("Param::ones_inference_only({name}): weight failed: {e}"));
        let dummy = &[1usize];
        let grad = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::ones_inference_only({name}): grad dummy failed: {e}"));
        let m = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::ones_inference_only({name}): m dummy failed: {e}"));
        let v = Tensor::zeros(dummy, dtype)
            .unwrap_or_else(|e| panic!("Param::ones_inference_only({name}): v dummy failed: {e}"));
        Self { name, weight, grad, m, v }
    }

    /// Zero out the gradient tensor.
    pub fn zero_grad(&mut self) {
        self.grad.fill_zero();
    }

    /// Borrow the weight tensor.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Mutably borrow the weight tensor.
    pub fn weight_mut(&mut self) -> &mut Tensor {
        &mut self.weight
    }

    /// Borrow the gradient tensor.
    pub fn grad(&self) -> &Tensor {
        &self.grad
    }

    /// Mutably borrow the gradient tensor.
    pub fn grad_mut(&mut self) -> &mut Tensor {
        &mut self.grad
    }

    /// Borrow the first moment (Adam m).
    pub fn m(&self) -> &Tensor {
        &self.m
    }

    /// Mutably borrow the first moment (Adam m).
    pub fn m_mut(&mut self) -> &mut Tensor {
        &mut self.m
    }

    /// Borrow the second moment (Adam v).
    pub fn v(&self) -> &Tensor {
        &self.v
    }

    /// Mutably borrow the second moment (Adam v).
    pub fn v_mut(&mut self) -> &mut Tensor {
        &mut self.v
    }

    /// Parameter name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Shape of the weight (and gradient, m, v).
    pub fn shape(&self) -> &[usize] {
        self.weight.shape()
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.weight.dtype()
    }

    /// Total number of elements.
    pub fn len(&self) -> usize {
        self.weight.len()
    }

    /// Whether the parameter has zero elements.
    pub fn is_empty(&self) -> bool {
        self.weight.is_empty()
    }
}

/// Zero the gradient of every parameter in the slice.
pub fn zero_grads(params: &mut [&mut Param]) {
    for p in params.iter_mut() {
        p.zero_grad();
    }
}
