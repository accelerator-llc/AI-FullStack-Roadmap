# 06-AI-Infra（精简版）

> 严格精选：每个子方向 × 每个梯度 ≥2 项且 ≤3 项（特殊情况 ≤4 项），零"参见丰富版"。
>
> 筛选原则：奠基之作 > 生产级代码 > 中文必读教程 > 国产 SOTA > 最佳入门教程 > 最经典综述。

---

## 目录

1. [训练框架](#1-训练框架)
2. [推理引擎](#2-推理引擎)
3. [算子优化与编译器](#3-算子优化与编译器)
4. [集群调度与资源管理](#4-集群调度与资源管理)
5. [存储与数据加载](#5-存储与数据加载)
6. [网络与互联技术](#6-网络与互联技术)
7. [国产 AI 基础设施生态](#7-国产-ai-基础设施生态)

---

## 1. 训练框架

### 🟢 初级

完成目标：理解三大训练框架（Megatron-LM/DeepSpeed/TorchTitan）的定位差异和核心功能，能跑通一个 ZeRO 训练示例。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **Megatron-LM: Training Multi-Billion Parameter Models** | 📄+💻 | NVIDIA · 2019-2025 | <https://github.com/NVIDIA/Megatron-LM> | 🏆 TP+PP 并行的工业标准框架——LLaMA/Qwen/DeepSeek 等主流模型的训练基础。追求极致性能选这个 | EN |
| 2 | **DeepSpeed: Extreme-Scale Model Training for Everyone** | 📄+💻 | Microsoft · 2020-2025 | <https://github.com/microsoft/DeepSpeed> | 🏆 ZeRO + Offload 的完整实现——"不改模型代码"的易用哲学。入门训练框架的首选 | EN |
| 3 | **TorchTitan: One-stop PyTorch Native Solution for Production Ready LLM Pretraining** | 📄+💻 | Meta · ICLR 2025 | <https://github.com/pytorch/torchtitan> · <https://arxiv.org/abs/2410.06511> | 🏆 PyTorch 原生分布式训练栈——FSDP2+TP+PP+CP+Float8 一站式方案。PyTorch 生态的未来方向 | EN |

### 🟡 进阶

完成目标：掌握 DeepSeek 自研框架 HAI-LLM 的设计哲学，理解 Megatron-Core 的模块化重构。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 4 | **HAI-LLM: DeepSeek 自研训练框架** | 📄 | DeepSeek-AI · 2024 | DSv3 报告第 4 章: <https://arxiv.org/abs/2412.19437> | 16-way PP + 64-way EP + ZeRO-1 DP，DualPipe 双向流水线——DeepSeek 没有用 Megatron/DeepSpeed 而是自研。理解"为什么顶级团队要自研框架" | EN |
| 5 | **Megatron-Core: Next-Generation Training Library** | 📘+💻 | NVIDIA · 2024-2025 | <https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core> | Megatron-LM 的核心库重构——模块化 TP/PP/DP/CP + 混合精度 + 分布式 Checkpoint。理解 NVIDIA 训练框架的最新架构 | EN |

### 🔴 资深

完成目标：掌握万卡级别训练框架的全栈设计（MegaScale/DualPipe），能理解自研训练框架的核心 trade-off。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 6 | **MegaScale: Scaling LLM Training to More Than 10,000 GPUs** | 📄+💻 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | 🏆 字节万卡训练框架！3D 并行通信重叠 + 故障恢复 + 可视化诊断——理解"万卡框架和百卡框架有什么不同" | EN+中文 |
| 7 | **DualPipe: DeepSeek-V3 双向流水线并行** | 💻 | DeepSeek · 2024 | <https://github.com/deepseek-ai/DualPipe> | 🏆 零气泡流水线并行的开源实现——双向调度 + 计算通信完全重叠。理解"PP 的终局方案" | EN+中文 |

---

## 2. 推理引擎

### 🟢 初级

完成目标：理解三大推理引擎（vLLM/SGLang/TensorRT-LLM）的核心差异，能跑通一个 vLLM 推理服务。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 8 | **vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention** | 📄+💻 | Kwon et al. · UC Berkeley · SOSP 2023 | <https://arxiv.org/abs/2309.06180> · <https://github.com/vllm-project/vllm> | 🏆 PagedAttention 革命——OS 级虚拟内存管理引入 KV Cache，开源推理引擎的事实标准。推理引擎的必读起点 | EN |
| 9 | **SGLang: Efficient Execution of Structured LLM Programs** | 📄+💻 | LMSYS · 2024 | <https://arxiv.org/abs/2312.11504> · <https://github.com/sgl-project/sglang> | 🏆 RadixAttention 前缀缓存 + 零开销 CPU 调度 + 灵活编程前端——DeepSeek 官方推荐引擎。与 vLLM 对比阅读 | EN |
| 10 | **TensorRT-LLM** | 📘+💻 | NVIDIA · 2023-2025 | <https://github.com/NVIDIA/TensorRT-LLM> | NVIDIA 官方极致性能方案——图编译优化 + FP8/INT4 + In-flight Batching。用 NVIDIA GPU 做推理的终极选择 | EN |

### 🟡 进阶

完成目标：掌握推理引擎的系统架构（调度器/内存管理/计算内核），能根据场景选择合适的推理引擎。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 11 | **A Survey of LLM Inference Systems** | 📄 | 2026 | <https://arxiv.org/abs/2506.21901> | 🏆 LLM 推理系统的全面综述！从算子→批处理→调度→内存管理的完整技术栈。理解推理引擎的"内部构造" | EN |
| 12 | **Taming the Titans: A Survey of Efficient LLM Inference Serving** | 📄 | INLG 2025 | <https://aclanthology.org/2025.inlg-main.32.pdf> | 从实例级到集群级的推理优化体系——PD 分离/请求调度/KV Cache/多路复用。读完就知道怎么选推理引擎以及为什么 | EN |
| 13 | **vLLM Ascend 插件** | 💻 | vLLM 社区+华为 · 2025 | <https://github.com/vllm-project/vllm-ascend> | 🏆 vLLM 官方支持的华为昇腾 NPU 后端！支持大 EP 并行和多模态模型。国产硬件的推理生态 | EN+中文 |

### 🔴 资深

完成目标：理解 PD 分离架构的生产级实现（Mooncake），掌握国产芯片推理引擎的全链路优化。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 14 | **Mooncake: A KVCache-centric Disaggregated Architecture** | 📄 | Moonshot AI + 清华 · 2024 | <https://arxiv.org/abs/2407.00079> | 🏆 PD 分离从理论走向大规模生产的里程碑！以 KV Cache 为中心的分离式架构——理解"推理集群如何像存算分离数据库一样设计" | EN |
| 15 | **xLLM: 国产芯片推理引擎** | 📘+💻 | 国产开源 · 2025 | <https://xllm.readthedocs.io/zh-cn/latest/> | 🏆 面向国产芯片的企业级推理引擎！通信-计算-存储全链路优化 + MoE 动态负载均衡 + Chunked Prefill。国产推理引擎的完整方案 | 中文 |

---

## 3. 算子优化与编译器

### 🟢 初级

完成目标：理解 CUDA 编程的基本层级（Thread/Warp/Block/Grid），能用 Triton 写简单的 GPU Kernel。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 16 | **CUDA C++ Programming Guide** | 📘 | NVIDIA · 持续更新 | <https://docs.nvidia.com/cuda/cuda-c-programming-guide/> | GPU 编程的基石——Thread/Warp/Block/Grid 层级 + Shared Memory + Tensor Core。写 CUDA Kernel 的必读手册 | EN |
| 17 | **Triton: Open-Source GPU Programming for Neural Networks** | 📄+💻 | Tillet et al. · OpenAI · 2019-2025 | <https://github.com/triton-lang/triton> | 🏆 用 Python 写 GPU Kernel！编译器自动处理 Tiling/共享内存/线程调度——写 Kernel 的门槛从"C++ 高手"降到"会 Python 就行" | EN |
| 18 | **FlashInfer: Kernel Library for LLM Serving** | 💻 | 社区 · 2024-2025 | <https://github.com/flashinfer-ai/flashinfer> | 高性能 Attention/GEMM/GEMV CUDA 内核库——vLLM 和 SGLang 的核心依赖。理解"推理引擎底层在跑什么 Kernel" | EN |

### 🟡 进阶

完成目标：理解 TVM 的自动调优和编译器栈，掌握 FlashAttention 的 IO 感知优化原理和编译器原生的通信计算重叠。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 19 | **TVM / Apache TVM: End-to-End DL Compiler** | 📄+💻 | 陈天奇等 · 2018-2025 | <https://tvm.apache.org/> · <https://github.com/apache/tvm> | 🏆 深度学习编译器标杆！AutoTVM 自动调优 + Relax IR + 多硬件后端。理解"编译器如何自动生成高性能 Kernel" | EN+中文 |
| 20 | **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** | 📄+💻 | Dao et al. · NeurIPS 2022 | <https://arxiv.org/abs/2205.14135> · <https://github.com/Dao-AILab/flash-attention> | 🏆 GPU Kernel 优化的教科书级案例——通过 Tiling + Recomputation 实现 IO 感知，2-4× 训练加速。理解"怎么写出一个改变行业的 Kernel" | EN |
| 21 | **Triton-distributed: Compiler-Native Overlapping** | 📄 | 2026 | <https://arxiv.org/abs/2504.19442> | Python 级别实现 AllGather+GEMM 和 GEMM+ReduceScatter 的通信计算重叠。理解"编译器如何自动做通信优化" | EN |

### 🔴 资深

完成目标：掌握 CUTLASS 的极致矩阵乘法模板，理解 PyTorch 2.0 的 JIT 编译栈。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 22 | **CUTLASS: CUDA Templates for Linear Algebra** | 💻 | NVIDIA · 2019-2025 | <https://github.com/NVIDIA/cutlass> | 🏆 矩阵乘法模板库的极致参考！Epilogue Fusion + Persistent Kernel + Ping-Pong SM。理解"一个矩阵乘法可以优化到什么程度" | EN |
| 23 | **torch.compile / TorchInductor / Dynamo** | 📘+💻 | Meta/PyTorch · 2023-2025 | <https://pytorch.org/docs/stable/torch.compiler.html> | PyTorch 2.0 的 JIT 编译栈——Dynamo 捕获图→Inductor 后端（Triton/C++/OpenAI Triton）→代码生成。理解"torch.compile 到底做了什么" | EN |

---

## 4. 集群调度与资源管理

### 🟢 初级

完成目标：理解 K8s 和 Slurm 在 AI 集群中的角色差异，掌握 Ray 的分布式编程模型。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 24 | **Kubernetes (K8s) for ML Workloads** | 📘 | CNCF · 持续更新 | <https://kubernetes.io/> | AI 集群编排的事实标准——GPU 调度/拓扑感知/弹性扩缩容。"AI 平台用什么管 GPU"的答案 | EN |
| 25 | **Ray: A Distributed Framework for Emerging AI Applications** | 📄+💻 | UC Berkeley · 2018-2025 | <https://github.com/ray-project/ray> | 🏆 分布式 AI 应用的统一框架——Ray Core + Ray Train + Ray Serve + Ray Data。从训练到推理的统一调度层 | EN |

### 🟡 进阶

完成目标：掌握 K8s 原生的模型服务（KServe），理解跨云编排（SkyPilot）的设计思路。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 26 | **KServe: Kubernetes Model Serving** | 💻 | KServe 社区 · 2024-2025 | <https://github.com/kserve/kserve> | K8s 原生的模型服务——InferenceService CRD + vLLM/TGI/TRT-LLM Runtime。生产环境推理部署的标准方案 | EN |
| 27 | **SkyPilot: Intercloud ML Orchestration** | 💻 | UC Berkeley · 2024-2025 | <https://github.com/skypilot-org/skypilot> | 跨云自动选最优 spot 实例——一键启动分布式训练/推理。"哪家云 GPU 便宜就用哪家"的自动化工具 | EN |

### 🔴 资深

完成目标：掌握万卡集群的故障恢复和调度策略，能设计生产级的集群运维方案。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 28 | **MegaScale 故障恢复与集群诊断** | 📄 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | 万卡集群的故障检测 + 自动恢复 + 3D 并行可视化诊断工具。理解"万卡集群每天都有硬件挂掉，训练不能停" | EN |
| 29 | **DeepSeek-V3 集群调度实践** | 📄 | DeepSeek-AI · 2024 | <https://arxiv.org/abs/2412.19437> | 2048×H800 的 16PP+64EP+ZeRO-1 DP 组合调度策略——DeepSeek 没有用 K8s/Slurm 而是自研调度。理解"顶级团队为什么自研调度系统" | EN |

---

## 5. 存储与数据加载

### 🟢 初级

完成目标：理解 PyTorch DataLoader 的多进程预取机制，掌握大规模数据流式加载的基本方案。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 30 | **PyTorch DataLoader / DataPipes** | 📘 | PyTorch · 持续更新 | <https://pytorch.org/docs/stable/data.html> | 数据加载的基础设施——多进程预取/Shuffle/Pin Memory。理解"数据怎么进入 GPU" | EN |
| 31 | **WebDataset / MosaicML Streaming** | 💻 | 社区/MosaicML · 2023-2025 | WebDataset: <https://github.com/webdataset/webdataset> | 大规模数据流式加载的两大开源方案——不用等全部下载完就可以开始训练。理解"TB 级数据怎么高效喂给 GPU" | EN |

### 🟡 进阶

完成目标：掌握 DeepSeek 3FS 的统一存储架构，理解异步 Checkpoint 的设计。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 32 | **3FS: DeepSeek 的 Fire-Flyer File System** | 📄+💻 | DeepSeek · 2025 | <https://github.com/deepseek-ai/3FS> | 🏆 180+ 存储节点 + 500+ SSD + RDMA！数据准备/Checkpoint/KVCache 三合一的统一存储。理解"顶级团队的存储方案" | EN+中文 |
| 33 | **Distributed Checkpointing (DCP)** | 📘 | PyTorch · 2024-2025 | <https://pytorch.org/docs/stable/distributed.checkpoint.html> | 异步 Checkpoint——DTensor 格式 + 5-15× 开销降低。理解"大模型保存和加载怎么不打断训练" | EN |

### 🔴 资深

完成目标：掌握万卡集群的数据加载和 Checkpoint 容错设计。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 34 | **MegaScale 数据加载优化** | 📄 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | All-Gather 预取与数据加载重叠——隐藏首个通信操作。理解"数据加载怎么不成为万卡训练的瓶颈" | EN |
| 35 | **大规模 Checkpoint 系统的容错设计** | 📄 | 字节跳动/Meta · 2024-2025 | MegaScale: <https://arxiv.org/abs/2402.15627> · TorchTitan: <https://arxiv.org/abs/2410.06511> | 异步 Checkpoint + 分布式 Checkpoint + 优雅降级恢复——MegaScale 和 TorchTitan 的容错方案代表了万卡集群的工业标准。理解"训练到一半 GPU 挂了怎么继续" | EN |

---

## 6. 网络与互联技术

### 🟢 初级

完成目标：理解 Scale-up（NVLink/NVSwitch）和 Scale-out（InfiniBand/RoCE）的区别，掌握 GPU 集群网络的基本拓扑。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 36 | **NVLink、InfiniBand、ROCE、DDC 集群网络技术分析** | ✍️ | 博客园 · 2025 | <https://www.cnblogs.com/wujianming-110117/p/18993606> | 🏆 中文社区最系统的 GPU 网络科普！NVLink/IB/RoCE/DDC 四大技术全解 + 选型分析。入门 GPU 互联的首选 | 中文 |
| 37 | **Survey of Intra-Node GPU Interconnection in Scale-Up Network** | 📄 | MDPI · 2025 | <https://www.mdpi.com/1999-5903/17/12/537> | NVLink/NVSwitch/PCIe/CXL/UALink/SUE/OISA 等全部 Scale-up 技术的系统综述——从学术视角理解 Scale-up 互联的技术全景 | EN |
| 38 | **NVLink 与纵向扩展网络：当 800G 以太网不够用时** | ✍️ | introl · 2026 | <https://introl.com/zh/blog/nvlink-scale-up-networking-gpu-interconnect-infrastructure-2025> | Scale-up (NVLink/NVSwitch/NVL72) vs Scale-out (IB/RoCE) 的清晰区分和带宽对比。理解"机内互联和机间互联是两回事" | 中文 |

### 🟡 进阶

完成目标：掌握 Meta 的 RoCEv2 万卡实战，理解 NCCL 的集合通信算法和 GPU 发起的 RDMA (GIN)。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 39 | **RDMA over Ethernet for Distributed AI Training at Meta Scale** | 📄 | Meta · SIGCOMM 2024 | <https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf> | 🏆 Meta 的 RoCEv2 万卡集群实战！GPUDirect + NCCL + DSCP-based PFC + Rail-optimized 拓扑。理解"为什么 Meta 选 RoCE 不选 InfiniBand" | EN |
| 40 | **NCCL: Optimized Inter-GPU Communication** | 📘+💻 | NVIDIA · 持续更新 | <https://github.com/NVIDIA/nccl> | GPU 集合通信的事实标准——AllReduce/AllGather/ReduceScatter 的 Ring/Tree/CollNet 算法。理解"GPU 之间怎么通信" | EN |
| 41 | **FuseLink: NVLink-Based Multi-NIC Communication** | 📄 | OSDI 2025 | <https://www.usenix.org/system/files/osdi25-ren.pdf> | 利用 NVLink 绕过 PCIe 瓶颈实现多 NIC 聚合通信——GPU 间通信带宽达 212GBps。理解"PCIe 是下一个瓶颈" | EN |

### 🔴 资深

完成目标：理解 Scale-up 互联的三大流派（NVLink/EthLink/UALink）及其技术差异，能分析国产替代方案的可行性。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 42 | **字节跳动 EthLink: GPU Scale-up 互联技术白皮书 (2025)** | 📘 | 字节跳动 · 2025 | InfoQ 报道: <https://xie.infoq.cn/article/afcbeafce6b0971d57294f6f0> | 🏆 国内首个基于以太网的 GPU Scale-up 协议！RDMA+Load/Store 双语义原生支持——对标 NVLink 的开放生态方案 | 中文 |
| 43 | **字节 EthLink vs UALink vs SUE：Scale-up 三大流派对比** | ✍️ | 腾讯云 · 2025 | <https://cloud.tencent.com/developer/article/2606053> | 🏆 中文社区最深入的 Scale-up 技术对比！NVLink/EthLink/UALink/SUE 四大方案的全面分析。理解"Scale-up 不是只有 NVIDIA 一条路" | 中文 |
| 44 | **超节点技术体系白皮书：以太全对等互联方案** | 📘 | 上海人工智能实验室 · DeepLink · 2025 | <https://deeplink-org.github.io/superpod-whitepaper/04-reference-designs/standard-ether/> | ETH-X/CLink/SUE/ESUN 等国产 Scale-up 方案的完整对比——以太方案成本为 NVLink 的 1/3.5-1/5。理解"国产替代的成本优势" | 中文 |

---

## 7. 国产 AI 基础设施生态

### 🟢 初级

完成目标：了解华为昇腾的完整软件栈（CANN+MindSpore），知道 vLLM/SGLang 已支持昇腾 NPU。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 45 | **华为昇腾 CANN + MindSpore** | 📘 | 华为 · 持续更新 | <https://www.hiascend.com/> | 🏆 国产 AI 基础设施的完整软件栈——CANN 异构计算架构 + MindSpore AI 框架。理解国产 AI 生态的"操作系统" | 中文 |
| 46 | **vLLM Ascend 插件 + SGLang 昇腾适配** | 💻 | vLLM 社区+华为 · 2025 | <https://github.com/vllm-project/vllm-ascend> | 🏆 vLLM 和 SGLang 均已官方支持昇腾 NPU！国产推理生态已与主流开源引擎打通 | EN+中文 |

### 🟡 进阶

完成目标：掌握昇腾推理引擎 MindIE 的四件套架构，理解 MindSpeed 在 RL 训练中的加速方案。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 47 | **MindIE 昇腾推理引擎** | 📘 | 华为 · 2024-2025 | <https://www.hiascend.com/developer/inference> | 昇腾自研推理引擎——Motor+LLM+SD+Turbo 四件套，128K 长序列 + 多维混合并行。理解"华为自己的推理方案" | 中文 |
| 48 | **MindSpeed / MindSpeed RL** | 💻 | 华为 · 2024-2025 | <https://github.com/Ascend/MindSpeed> | 昇腾的 Megatron 适配 + 强化学习加速——已支持 GRPO/RLHF。国产 NPU 上的训练和 RL 加速 | 中文 |

### 🔴 资深

完成目标：理解 DeepSeek-V3 的硬件-模型协同设计哲学，掌握国产 GPU/NPU 的训练框架适配现状。

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 49 | **DeepSeek-V3 硬件-模型协同设计** | 📄 | 2026 | <https://arxiv.org/abs/2505.09343> | 🏆 H800 的硬件瓶颈分析 + Multi-Plane 网络拓扑 + Node-Limited Routing + FP8 全流程。理解"硬件受限条件下如何设计模型和训练系统" | EN+中文 |
