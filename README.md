# Experiment 5: Neural Network Layers in CUDA

- **Course:** Cloud / GPU Computing Laboratory (Parallel & Distributed Computing)
- **Target GPU / Architecture:** NVIDIA RTX 4500 Ada Generation (AD104, Compute Capability 8.9, 24 GB GDDR6)
- **Host Platform & OS:** Windows 10/11 64-bit / Linux x86_64, CUDA Toolkit 13.0, MSVC v143 / GCC
- **Workload:** 2-Layer Feed-Forward Neural Network Forward Pass (Batch: 256, Input: 128, Hidden: 64, Output: 10, Repeats: 20)
- **Custom CUDA Kernels:** 2D Tiled Matrix Multiplication with Bias (`matrixMulBiasKernel`), 1D Elementwise ReLU (`reluKernel`), 1D Elementwise Sigmoid (`sigmoidKernel`)

---

## 1. Objective

The primary objectives of this experiment are:
1. **Custom CUDA Kernel Implementation:** Design, implement, and launch GPU kernels in CUDA C++ for fundamental neural network forward-pass operations:
   - Dense linear layer (GEMM) with additive bias vector broadcasting: $Z = X \cdot W + b$.
   - Rectified Linear Unit (ReLU) activation function: $A = \max(0, Z)$.
   - Sigmoid activation function: $Y = \sigma(Z) = \frac{1}{1 + e^{-Z}}$.
2. **Execution Pipeline Management:** Manage explicit memory allocation (`cudaMalloc`), host-to-device transfers (`cudaMemcpyHostToDevice`), device-to-host transfers (`cudaMemcpyDeviceToHost`), and resource cleanup (`cudaFree`).
3. **Execution Ordering & Stream Semantics:** Leverage the CUDA default (null) stream to enforce sequential dependency preservation across consecutive layer launches ($Z_1 \to A_1 \to Z_2 \to Y$) without manual CPU synchronization between kernels.
4. **Numerical Validation:** Compare CPU reference outputs against GPU outputs across all output neurons using strict absolute error bounds ($|y_{\text{CPU}} - y_{\text{GPU}}| < 10^{-4}$).
5. **Rigorous Dual-Scope Timing:** Measure and contrast:
   - **Kernel-Only Execution Time:** High-resolution GPU timestamping via CUDA events (`cudaEventRecord`, `cudaEventElapsedTime`) isolating computational kernel latency.
   - **End-to-End Execution Time:** Host-side high-resolution wall-clock timing (`std::chrono::high_resolution_clock`) capturing memory copies, runtime launch overhead, and device synchronization.
   - Evaluate Amdahl's Law and PCIe transfer overhead on attainable GPU speedup.

---

## 2. Theory & Concepts

### 2.1 Multi-Layer Feed-Forward Neural Network Architecture
The benchmark evaluates inference (forward propagation) across a two-layer fully connected (dense) architecture:

```
Input Vector X         Hidden Layer (Z1, A1)               Output Layer (Z2, Y)
[Batch: 256, 128]      Weights W1: [128, 64], Bias b1: [64]  Weights W2: [64, 10], Bias b2: [10]
      │                               │                                   │
      ▼                               ▼                                   ▼
┌───────────┐      ┌───────────────────────────────┐      ┌───────────────────────────────┐
│ Input X   │ ───► │ Layer 1: Z1 = X * W1 + b1     │ ───► │ Layer 2: Z2 = A1 * W2 + b2    │ ───► Output Y
└───────────┘      │ Activation: A1 = ReLU(Z1)     │      │ Activation: Y = Sigmoid(Z2)   │      [256, 10]
                   └───────────────────────────────┘      └───────────────────────────────┘
```

1. **Layer 1 (Dense + Bias + ReLU):**
   $$Z_1 = X \cdot W_1 + \mathbf{1} \cdot b_1^T \quad \text{where } X \in \mathbb{R}^{256 \times 128}, W_1 \in \mathbb{R}^{128 \times 64}, b_1 \in \mathbb{R}^{64}$$
   $$A_1 = \text{ReLU}(Z_1) = \max(0, Z_1) \quad (A_1 \in \mathbb{R}^{256 \times 64})$$

2. **Layer 2 (Dense + Bias + Sigmoid):**
   $$Z_2 = A_1 \cdot W_2 + \mathbf{1} \cdot b_2^T \quad \text{where } A_1 \in \mathbb{R}^{256 \times 64}, W_2 \in \mathbb{R}^{64 \times 10}, b_2 \in \mathbb{R}^{10}$$
   $$Y = \sigma(Z_2) = \frac{1}{1 + e^{-Z_2}} \quad (Y \in \mathbb{R}^{256 \times 10})$$

### 2.2 CUDA Kernel Mapping & Thread Geometry

#### 1. Matrix Multiplication with Bias (`matrixMulBiasKernel`)
Given matrix $A \in \mathbb{R}^{M \times K}$, matrix $B \in \mathbb{R}^{K \times N}$, and column bias vector $b \in \mathbb{R}^N$, each thread computes a unique element of output matrix $C \in \mathbb{R}^{M \times N}$:
$$C[\text{row}, \text{col}] = \sum_{k=0}^{K-1} A[\text{row}, k] \cdot B[k, \text{col}] + b[\text{col}]$$

- **Thread Index Calculation:**
  $$\text{row} = \text{blockIdx.y} \times \text{blockDim.y} + \text{threadIdx.y}$$
  $$\text{col} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$
- **Boundary Guard:** Threads satisfy $\text{row} < M \land \text{col} < N$. Unused threads in boundary blocks terminate immediately to prevent out-of-bounds memory corruption.
- **Block Configuration:** 2D thread block of $16 \times 16 = 256$ threads (`dim3(16, 16)`).
- **Grid Configuration:** $\text{gridDim.x} = \lceil N / 16 \rceil$, $\text{gridDim.y} = \lceil M / 16 \rceil$.

#### 2. Elementwise Activation Kernels (`reluKernel`, `sigmoidKernel`)
- Flattened 1D array indexing: $\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$.
- Guard: $\text{idx} < \text{total\_elements}$.
- **ReLU Kernel:**
  $$\text{data}[\text{idx}] = \begin{cases} \text{data}[\text{idx}] & \text{if } \text{data}[\text{idx}] > 0 \\ 0.0\text{f} & \text{otherwise} \end{cases}$$
- **Sigmoid Kernel:**
  $$\text{data}[\text{idx}] = \frac{1.0\text{f}}{1.0\text{f} + \exp(-\text{data}[\text{idx}])}$$
- Block configuration: 1D thread blocks of 256 threads (`dim3(256)`). Grid configuration: $\lceil \text{total\_elements} / 256 \rceil$.

### 2.3 Timing Methodology & Measurement Scopes

```
End-to-End Scope (Host Wall-Clock: std::chrono::high_resolution_clock)
┌───────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Host-to-Device Copies │           Kernel-Only Execution Scope (CUDA Events)           │ Device-to-Host│
│  (cudaMemcpy H2D)     │  cudaEventRecord(start) ──► Kernels ──► cudaEventRecord(stop) │  (cudaMemcpy) │
│   X, W1, b1, W2, b2   │      (MatMul1 -> ReLU -> MatMul2 -> Sigmoid)                  │       Y       │
└───────────────────────┴───────────────────────────────────────────────────────────────┴───────────────┘
```

1. **Kernel-Only Timing:**
   - Captured strictly on device using GPU hardware timestamps (`cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`).
   - Measures only active streaming multiprocessor (SM) execution across the four kernel dispatches.
   - Excludes bus transfer latencies.
2. **End-to-End Timing:**
   - Captured on host CPU using `std::chrono::high_resolution_clock::now()`.
   - Captures PCIe host-to-device transfers of input tensor $X$, weight matrices $W_1, W_2$, and bias vectors $b_1, b_2$.
   - Captures kernel launch driver queueing latencies and GPU pipeline synchronization (`cudaDeviceSynchronize()`).
   - Captures final device-to-host copy of inference predictions $Y$.
3. **Warm-Up Phase:**
   - One complete forward pass is dispatched prior to benchmark measurement loops to force CUDA driver context initialization, runtime lazy loading, and GPU clock ramping.

---

## 3. Repository Structure

```
exp-5/
├── .gitignore                    # Ignores build artifacts (.exe, .o, *.pdf)
├── neural_network.cu             # Complete CUDA C++ source code (kernels, CPU reference, tests)
├── results.md                    # Raw benchmark log captured on RTX 4500 Ada
├── Screenshot 2026-11-28 090324.png # High-resolution terminal execution screenshot
└── README.md                     # Comprehensive lab report, analysis, and viva guide
```

---

## 4. Compilation & Execution Guide

### 4.1 System Prerequisites
- **Compiler:** `nvcc` (NVIDIA CUDA Compiler Driver) from CUDA Toolkit 12.x or 13.x.
- **Host C++ Toolchain:** MSVC v143 (Visual Studio 2022 Build Tools) on Windows, or GCC $\ge 9.4$ on Linux.
- **Compute Capability:** Optimized for sm_89 (Ada Lovelace), but backward-compatible with sm_70, sm_75, sm_80, sm_86.

### 4.2 Compilation Commands

**Windows Developer Command Prompt:**
```powershell
nvcc -O3 -arch=sm_89 neural_network.cu -o neural_network.exe
```

**Linux / macOS (Remote CUDA Host):**
```bash
nvcc -O3 -arch=sm_89 neural_network.cu -o neural_network
```

*(If compiling on a different GPU architecture, omit `-arch=sm_89` to use nvcc default or specify `-arch=sm_XX` corresponding to your device).*

### 4.3 Execution
```bash
./neural_network
# Windows:
neural_network.exe
```

---

## 5. Experimental Results & Verification

### 5.1 Terminal Execution Screenshot
Below is the execution screenshot captured from the NVIDIA RTX 4500 Ada Generation workstation:

![Terminal Execution Results](Screenshot%202026-11-28%20090324.png)

---

### 5.2 Unit Verification of Individual Kernels
Before timing the end-to-end forward pass, isolated unit tests with known analytical values were executed to verify mathematical correctness:

| Unit Test Name | Test Conditions / Dimensions | Expected Result | Actual Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Matrix Mul + Bias** | $2 \times 3 \times 2$, Known integer weights & bias | Analytical match | Matched reference | **PASSED** |
| **ReLU Kernel** | Mixed sign vector $\{-2.0, -0.5, 0.0, 1.5, 4.0\}$ | Negative clamped to $0$, positive unchanged | Exact match | **PASSED** |
| **Sigmoid Kernel** | Array $\{-2.0, 0.0, 2.0\}$ | Values mapped to $(0, 1)$ range | Exact match | **PASSED** |

---

### 5.3 Two-Layer Forward Pass Performance & Speedup

**Workload Dimensions:**
- Batch Size ($M$): $256$ samples
- Input Features ($K_1$): $128$
- Hidden Layer Neurons ($N_1 = K_2$): $64$
- Output Neurons ($N_2$): $10$
- Benchmark Iterations: $20$ measured repeats (preceded by GPU warm-up)

#### Execution Time & Speedup Comparison Table

| Execution Mode / Scope | Measurement Method | Execution Time (ms) | Speedup vs. CPU ($\times$) |
| :--- | :--- | :---: | :---: |
| **CPU Reference Forward Pass** | `std::chrono::high_resolution_clock` | **0.565584 ms** | $1.000\times$ (Baseline) |
| **GPU Kernel-Only Execution** | CUDA Events (`cudaEventElapsedTime`) | **0.020634 ms** | **27.410812×** |
| **GPU End-to-End Execution** | `std::chrono::high_resolution_clock` (H2D + Kernels + D2H) | **0.121212 ms** | **4.666088×** |

#### Numerical Verification Against CPU Reference
- **Maximum Absolute Output Difference:** `0.000000` ($< 10^{-4}$ tolerance threshold)
- **Validation Result:** **CPU and GPU outputs: MATCH (within tolerance)**
- **Sample Output Values (First 10 predictions of Batch 0):**
  ```text
  0.498196  0.503101  0.508006  0.512911  0.517814  0.497729  0.502638  0.507548  0.512457  0.517364
  ```

---

## 6. In-Depth Analysis & Discussion

### 6.1 Kernel-Only vs. End-to-End Speedup (The Memory Transfer Wall)
A critical insight demonstrated by this experiment is the stark divergence between **Kernel-Only Speedup (27.41×)** and **End-to-End Speedup (4.67×)**:
1. **Raw Compute Superiority:** The NVIDIA RTX 4500 Ada features 7,680 CUDA cores operating at boost clocks up to 2.58 GHz. When matrices reside in fast GPU GDDR6 VRAM, computing matrix products and elementwise activations takes a mere **$20.63\ \mu\text{s}$**, compared to $565.58\ \mu\text{s}$ on the host CPU.
2. **PCIe Transfer Overhead:** Moving input tensors, weight matrices, and biases across the host PCIe bus into device memory and reading back outputs consumes:
   $$t_{\text{PCIe}} \approx t_{\text{end-to-end}} - t_{\text{kernel-only}} = 0.121212\text{ ms} - 0.020634\text{ ms} = 0.100578\text{ ms}$$
   Over **$82.9\%$ of total GPU execution time** is consumed purely by PCIe bus data transmission and runtime API calls!
3. **Implication for Deep Learning Pipelines:** In production inference serving, weights are retained permanently on the device (weights are transferred only once during model loading). Subsequent batches only incur input transfer and output retrieval overhead, or inputs are streamed asynchronously across overlapping CUDA streams to amortize transfer costs toward the theoretical $27.41\times$ compute bound.

### 6.2 Stream Execution & Dependency Preservation
In CUDA, kernel launches issued to the default stream (stream `0`) are executed in strict FIFO (First-In, First-Out) order on the hardware:
$$\text{matrixMulBiasKernel}(L_1) \longrightarrow \text{reluKernel}(L_1) \longrightarrow \text{matrixMulBiasKernel}(L_2) \longrightarrow \text{sigmoidKernel}(L_2)$$
Even though asynchronous from the CPU's perspective, hardware dependencies are maintained without explicit `cudaDeviceSynchronize()` between layer kernels. This eliminates unnecessary CPU-GPU synchronization stalls within the forward-pass pipeline.

### 6.3 Numerical Precision & Floating-Point Determinism
The maximum absolute difference between the CPU and GPU outputs was measured at **$0.000000$**:
- Both CPU and GPU implementations operated on standard 32-bit single-precision IEEE 754 floating-point values (`float`).
- For moderate batch sizes and inner dimensions ($K=128, 64$), rounding error accumulations remain identical.
- Noticeable divergence only arises in ultra-deep networks or when Fused Multiply-Add (FMA) instructions contract intermediate rounding steps on the GPU that standard CPU FPUs perform separately.

---

## 7. Key Observations & Summary

- **High Computational Throughput:** Custom CUDA kernels achieved a **27.41× kernel compute speedup** over optimized single-threaded C++ execution.
- **Transfer Bottleneck:** Host-to-device and device-to-host PCIe transfers reduced the achievable end-to-end speedup to **4.67×**, reinforcing that batching and pinned memory caching are mandatory for GPU-accelerated inference.
- **Mathematical Equivalence:** Zero numerical deviation ($0.000000$ max absolute difference) confirms that the parallel thread-to-neuron mapping maintains strict algebraic fidelity.
- **Default Stream Ordering:** Sequential kernel execution on the default stream guarantees data hazard avoidance without CPU synchronization overhead.

---

## 8. Viva-Voce Questions & Comprehensive Answers

### Q1: What is a CUDA kernel?
**Answer:** A CUDA kernel is a C/C++ function declared with the `__global__` execution space specifier that is executed on the GPU device in parallel across thousands of concurrent threads. A kernel is launched by the host using the execution configuration syntax `<<<gridDim, blockDim>>>(...)`.

### Q2: What is the difference between host and device memory?
**Answer:** 
- **Host Memory:** The standard system RAM managed by the CPU and operating system.
- **Device Memory:** Dedicated high-bandwidth physical memory (DRAM / GDDR6 / HBM) located on the GPU graphics card. The CPU and GPU operate in separate physical address spaces (unless using Unified Virtual Memory), requiring explicit data transfers via `cudaMemcpy`.

### Q3: What do `blockIdx`, `blockDim`, and `threadIdx` represent?
**Answer:** 
- `threadIdx`: A built-in 3D vector (`x, y, z`) identifying the thread's local coordinate within its thread block.
- `blockDim`: A built-in 3D vector specifying the dimensions (number of threads) of the block.
- `blockIdx`: A built-in 3D vector identifying the block's coordinate within the overall execution grid.
Together, they establish a thread's global index: $\text{global\_id} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$.

### Q4: Why is a boundary check required in a CUDA kernel?
**Answer:** Thread blocks are allocated in fixed multiples (e.g., 16 threads, 32 threads, 256 threads). When the problem dimension $N$ is not an exact multiple of the block dimension, the grid must round up ($\lceil N / \text{blockDim} \rceil$) to cover all data elements. Threads with indices $\ge N$ would perform out-of-bounds array reads and writes without an explicit boundary check (`if (idx < N)`), causing silent memory corruption or segmentation faults.

### Q5: What is matrix multiplication with bias?
**Answer:** It is the foundational affine transformation in deep learning dense layers: $C = A \cdot B + b$. Each row of input activations is multiplied by the weight matrix, and a 1D bias vector is broadcast across every row of the resulting matrix:
$$C[\text{row}, \text{col}] = \left(\sum_{k=0}^{K-1} A[\text{row}, k] \cdot B[k, \text{col}]\right) + b[\text{col}]$$

### Q6: Define ReLU and Sigmoid.
**Answer:**
- **ReLU (Rectified Linear Unit):** $\text{ReLU}(x) = \max(0, x)$. It is computationally efficient, introduces non-linearity, and alleviates the vanishing gradient problem in deep networks.
- **Sigmoid:** $\sigma(x) = \frac{1}{1 + e^{-x}}$. It squashes real-valued inputs into the interval $(0, 1)$, widely used for output probabilities in binary and multi-label classification.

### Q7: What is a forward pass?
**Answer:** The forward pass is the inference phase of a neural network where input data flows sequentially through layers—multiplying weights, adding biases, and applying non-linear activation functions—to generate final predictions, without updating weights or computing backpropagation gradients.

### Q8: Does this experiment train the neural network?
**Answer:** No. This experiment implements and profiles forward-pass inference only. There is no loss function evaluation, backpropagation, gradient calculation, or optimizer parameter update.

### Q9: Why are CUDA events used for kernel timing?
**Answer:** CUDA kernel launches are asynchronous: the host CPU enqueues the launch into the GPU command buffer and returns immediately before the GPU completes the work. CPU timers (`std::chrono`) would only measure the trivial launch enqueue time unless forced to stall with `cudaDeviceSynchronize()`. CUDA events (`cudaEventRecord`) insert timestamp markers directly into the GPU hardware pipeline, enabling microsecond-accurate timing without halting the CPU or altering GPU scheduling behavior.

### Q10: What is the difference between kernel-only and end-to-end timing?
**Answer:**
- **Kernel-Only Timing:** Measures only the time during which GPU streaming multiprocessors (SMs) are executing kernel instructions on data already residing in GPU memory.
- **End-to-End Timing:** Measures total wall-clock time from the initial host-to-device memory copy, through kernel execution and synchronization, to the final device-to-host memory copy of results.

### Q11: Why can GPU data-transfer overhead reduce speedup?
**Answer:** PCIe bus bandwidth (typically 16–32 GB/s for PCIe 3.0/4.0) is orders of magnitude slower than on-chip GPU memory bandwidth (typically 500–1000+ GB/s). For small workloads or quick kernels, the latency and bandwidth limitations of transferring data across the PCIe bus dominate total execution time, drastically reducing end-to-end speedup according to Amdahl's Law.

### Q12: How is maximum absolute output difference calculated?
**Answer:** It is the maximum difference across all matrix elements between the CPU reference and GPU results:
$$\Delta_{\max} = \max_{i} \left| y_{\text{CPU}}[i] - y_{\text{GPU}}[i] \right|$$
If $\Delta_{\max} < 10^{-4}$, the GPU calculation is validated as numerically identical within floating-point tolerance.

### Q13: Why might CPU and GPU floating-point results differ slightly?
**Answer:** Due to non-associativity of floating-point arithmetic ($(a + b) + c \neq a + (b + c)$). GPUs perform parallel reductions and multiply-adds in different summation orders than sequential CPU loops, and GPUs often use hardware Fused Multiply-Add (FMA) instructions which perform a multiply and add with a single rounding step, whereas CPUs may perform separate multiply and add steps with double rounding.

### Q14: What does a speedup of 19.87× mean?
**Answer:** It indicates that the GPU executes the designated workload in $\frac{1}{19.87}$ of the time required by the CPU (i.e., approximately $95\%$ reduction in execution time).

### Q15: Why is the GPU warmed up before timing?
**Answer:** The initial kernel invocation incurs one-time initialization overheads, including CUDA driver context creation, runtime library initialization, memory allocation page mapping, and dynamic GPU core frequency boost ramp-up. A warm-up pass eliminates these anomalous first-run latencies from experimental measurements.

---

## 9. Conclusion

In this experiment, custom CUDA kernels for 2D matrix multiplication with bias broadcasting, ReLU activation, and Sigmoid activation were designed, implemented, and validated. The two-layer forward pass achieved complete numerical agreement with the CPU reference implementation ($0.000000$ error). Benchmark measurements on the NVIDIA RTX 4500 Ada Generation GPU revealed a **27.41× kernel compute speedup** and a **4.67× end-to-end speedup**, clearly exposing the impact of PCIe bus transfer latency and reinforcing the necessity of memory staging and pipeline overlapping in high-performance GPU computing.
