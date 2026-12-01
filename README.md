# Boid_Simulation
Flock Simulation using Boids Model
# Swarm Intelligence: Emergent Collective Motion & Decision-Making

**Name:** Martín Campos  
**Affiliation:** Universidad Nacional Automoma de México (UNAM) 

---

## 🎯 Main Aim

The primary objective of this project is to achieve **swarm intelligence**, establishing that coherent collective motion requires no leader, no central plan, and no individual agent capable of perceiving the entire group.

Through local interactions alone, the simulated flock demonstrates emergent capabilities to:
* **Split around obstacles** and reform smoothly on the far side.
* **Change direction** cohesively as a single body.
* **Recover coherence** after external disruption.

> **Note:** None of these macroscopic behaviors are explicitly programmed; they emerge naturally from local rules.

---

## 📚 Theoretical Framework

### The Boids Model
**Boids** is an agent-based model of flocking developed by Craig Reynolds in 1986 and presented at SIGGRAPH in 1987 (*"Flocks, Herds, and Schools: A Distributed Behavioral Model"*). Each simulated bird—a *boid* (bird-oid object)—follows three simple steering rules that reference only its nearby neighbors. Flocking is the emergent result.

### Agent-Based Modeling (ABM)
Agent-based modeling simulates a complex system by representing its individuals explicitly—their state, rules, and interactions—and letting aggregate behavior arise from executing them. It stands in contrast to equation-based modeling, which posits aggregate variables and writes down their global dynamics directly.

An ABM consists of three core elements:
1. **Agents:** Autonomous entities with specific attributes and behaviors.
2. **Environment:** The spatial domain the agents occupy and act upon.
3. **Rules:** The local logic governing how agents interact with each other and their environment.

---

## ⚙️ Methodological Framework

### 1. Boids: The Three Local Rules

Each boid computes three steering behaviors based solely on flockmates within its local perception radius:

* **Separation:** Steers away from crowding, with repulsive force increasing as neighbors get closer. This prevents collisions and maintains minimum spacing.
* **Alignment:** Steers toward the average heading of local neighbors. This produces parallel motion and coordinated turns.
* **Cohesion:** Steers toward the average position (center of mass) of local neighbors. This holds the flock together, balancing separation.

Because no boid knows the flock'\''s overall shape, size, or heading, **locality** is what allows the system to scale and makes its behavior truly emergent rather than choreographed.

#### Mathematical Formulation

For boid $i$ at position $\mathbf{p}_i$ with velocity $\mathbf{v}_i$:

**Separation**, over neighbors $N_i$ within the separation radius, using inverse-square repulsion:

$$
\mathbf{F}_{\text{sep}, i} = \sum_{j \in N_i} \frac{\mathbf{p}_i - \mathbf{p}_j}{\lVert \mathbf{p}_i - \mathbf{p}_j \rVert^2}
$$

**Alignment**, over neighbors $A_i$ within the alignment radius:

$$
\mathbf{F}_{\text{align}, i} = \left( \frac{1}{|A_i|} \sum_{j \in A_i} \mathbf{v}_j \right) - \mathbf{v}_i
$$

**Cohesion**, over neighbors $C_i$ within the cohesion radius:

$$
\mathbf{F}_{\text{coh}, i} = \left( \frac{1}{|C_i|} \sum_{j \in C_i} \mathbf{p}_j \right) - \mathbf{p}_i
$$

**Total Steering Force**, combined by scalar weights and integrated over time:

$$
\mathbf{F}_i = w_{\text{sep}}\mathbf{F}_{\text{sep}, i} + w_{\text{align}}\mathbf{F}_{\text{align}, i} + w_{\text{coh}}\mathbf{F}_{\text{coh}, i}
$$

---

### 2. Collective Decision-Making Model

The most common commitment mechanism in collective systems is a **quorum threshold**. Support for a given option accumulates among individuals; once it crosses a threshold $T$, the group commits to the action:

$$
P(commit \mid n) = \begin{cases} 0 & \text{if } n < T \\ f(n) & \text{if } n \ge T \end{cases}
$$

where $n$ represents the current support level and $f(n)$ is a monotonically increasing function above the threshold. This nonlinearity is essential: it converts a graded, noisy signal into a categorical, decisive collective action.

#### Role of Quorum Thresholds
Quorums perform four critical functions simultaneously:
1. **Prevent premature commitment:** Forces adequate evaluation before acting.
2. **Filter noise:** Distinguishes a genuine environmental trend from random fluctuations.
3. **Enable decisiveness:** Provides a sharp transition from deliberation to action rather than indefinite drift.
4. **Create hysteresis:** Reversing a decision requires more evidence than making it did, stabilizing the group against rapid oscillation (*thrashing*).

> **The Speed–Accuracy Tradeoff:** Choosing the threshold $T$ governs the balance between reaction speed and decision quality. Low thresholds lead to fast but error-prone decisions; high thresholds yield slow but accurate collective choices.

---

## 📊 Results & Simulation

### Visual Overview

![Emergent Collective Motion and Quorum Decision-Making](assets/boids_quorum.gif)

* **Left panel (Spatial dynamics):** Agents move under local separation, alignment, and cohesion rules. Blue markers indicate undecided boids; orange markers indicate boids that have crossed the local quorum threshold $T$ toward the directional cue.
* **Right panel (Quantitative metrics):** Tracks **polarization** (group alignment coherence in $[0, 1]$) and **committed fraction** (proportion of agents committed to the new heading) across simulation frames.

### Observed Emergent Behaviors
1. **Obstacle Splitting & Reforming:** When encountering a static obstacle, local separation and obstacle-avoidance forces split the group smoothly and cohesion/alignment reunite the flock downstream.
2. **Cohesive Turn via Local Quorum:** Introducing a directional cue to a small minority triggers local quorum adoption ($n_i \ge T$), propagating a coherent body turn without central coordination.
3. **Post-Disruption Recovery:** After an external velocity impulse scatters agents, local rules restore alignment and spatial cohesion over subsequent steps.

### Baseline Simulation Parameters

| Parameter | Description | Typical Value |
| :--- | :--- | :--- |
| $r_{\text{sep}}, r_{\text{align}}, r_{\text{coh}}$ | Local perception radii | `25.0`, `55.0`, `70.0` (or scaled for small $N$) |
| $w_{\text{sep}}, w_{\text{align}}, w_{\text{coh}}$ | Steering rule weights (with $\\pm 10\\%$ individual heterogeneity) | `35.0`, `1.2`, `0.8` |
| $T$ | Local quorum threshold (committed neighbors required) | `3` (or `1–2` for small flocks of 4–6 boids) |
| $v_{\\max}, f_{\\max}$ | Maximum speed and steering force magnitude | `12.0`, `8.0` |

---

## 🛠️ Installation & Usage

numpy>=1.24.0
matplotlib>=3.7.0
pillow>=9.5.0
AI support: Gemini 
