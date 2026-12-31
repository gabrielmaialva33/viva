# 2. Related Work

## 2.1 Quality-Diversity Algorithms

Quality-Diversity (QD) optimization represents a paradigm shift from single-objective optimization toward maintaining a diverse collection of high-performing solutions. The field emerged from the observation that diversity maintenance can improve both exploration and final solution quality.

**Novelty Search** (Lehman & Stanley, 2011) demonstrated that optimizing purely for behavioral novelty can outperform fitness-based search in deceptive domains. However, novelty search alone does not guarantee high-quality solutions.

**MAP-Elites** (Mouret & Clune, 2015) discretizes the behavioral space into a grid and maintains the highest-fitness solution in each cell. The algorithm has been successfully applied to robotics (Cully et al., 2015), game playing (Fontaine et al., 2020), and procedural content generation (Gravina et al., 2019).

**CVT-MAP-Elites** (Vassiliades et al., 2018) replaces the uniform grid with Centroidal Voronoi Tessellation, improving coverage in high-dimensional behavior spaces. HoloMAP, in our repository, uses HRR projections with a similar aim, but this paper does not evaluate it.

**CMA-ME** (Fontaine & Nikolaidis, 2021) combines MAP-Elites with CMA-ES for continuous optimization, achieving state-of-the-art results on QD benchmarks. Our fixed-network trainer tries something simpler: single NES steps that start from elites of the grid.

## 2.2 NEAT and Topology Evolution

**NEAT** (Stanley & Miikkulainen, 2002) revolutionized neuroevolution by evolving both network topology and weights simultaneously. Key innovations include:

- Historical markings (innovation numbers) for crossover alignment
- Speciation to protect structural innovations
- Minimal network initialization with complexification

**HyperNEAT** (Stanley et al., 2009) extends NEAT with indirect encoding through Compositional Pattern-Producing Networks (CPPNs), enabling evolution of large-scale networks with geometric regularities.

**NEAT-Python** and **neat-gru** provide widely-used implementations, but none leverage GPU acceleration for the core NEAT operations. Our NEAT trainer also evaluates on the CPU.

## 2.3 GPU-Accelerated Neuroevolution

**EvoJAX** (Tang et al., 2022) implements neuroevolution algorithms in JAX, achieving significant speedups through vectorized operations. However, it focuses on fixed-topology networks and does not support NEAT-style structural mutation.

**PGPE-GPU** and **OpenAI-ES** implementations demonstrate that population-based methods can benefit enormously from GPU parallelism when network architectures are fixed.

**GPU-based Differential Evolution** (Wang et al., 2013) reports speedups of up to 75x over the CPU, but it optimizes real vectors of fixed length, not network topologies.

VIVA-QD does not compete with these systems on speed: both of its trainers evaluate on the CPU. What it explores is writing the search in a functional language, Gleam, on the Erlang virtual machine.

## 2.4 Holographic Reduced Representations

**HRR** (Plate, 1995) provides a distributed representation for symbolic structures using circular convolution. Key properties include:

- Binding: Two vectors can be bound via circular convolution
- Unbinding: Approximate retrieval via circular correlation
- Superposition: Multiple bindings can be summed
- Fixed dimensionality regardless of structure depth

HRRs have been applied to:
- Analogical reasoning (Eliasmith, 2013)
- Neural semantic memory (Gayler, 2003)
- Cognitive architectures (Rachkovskij, 2001)

Our repository has a grid that encodes genomes with HRR. The runs in this paper do not use it.

## 2.5 Erlang/OTP in Machine Learning

The Erlang ecosystem has seen limited adoption in ML due to historical performance concerns. Recent developments include:

**Nx** (Numerical Elixir) provides tensor operations with backend-agnostic compilation to CPU/GPU. However, Nx targets direct computation rather than evolutionary algorithms.

**Axon** builds neural network abstractions on Nx but lacks neuroevolution support.

**Rustler** enables Rust NIFs with automatic NIF safety checks, forming the bridge between BEAM and native code that VIVA-QD exploits.

In VIVA-QD, the virtual machine runs the search logic and native code does the heavy arithmetic. The trainers do not use OTP supervision.

## 2.6 Positioning VIVA-QD

| System | QD Support | NEAT Topology | GPU Accel | Fault Tolerant |
|--------|-----------|---------------|-----------|----------------|
| NEAT-Python | No | Yes | No | No |
| EvoJAX | Limited | No | Yes | No |
| CMA-ME | Yes | No | CPU only | No |
| VIVA-QD | Yes | One of two trainers | No | No |
