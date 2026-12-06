# Data-driven-eft: automatic discovery of effective theories for high-dimensional complex dynamical systems from data

This is the repository that aims at teaching large langauge model to propose and validate an effective theory on a coarse grained grid for a given high-dimensional dynamical equation on a fine grid, in Mori-Zwanzig formalism. 

This project is highly interdisciplinary. I am trying to combine dynamical systems, stochastic differential equations, tensor networks, renormalizations, computational fluid dynamics, and machine learning algorithms together, with the purpose to help people in simulating complex behaviors, such as turbulence, efficiently. I am developing this project slowly and also welcome collaborations with any people who specalize in one of the mentioned fields. 

Currently, a first demo is completed. For a quick demonstration of the demo, I recommand to read `02_llm_pipeline` in `notebooks`, as this is the only notebook that is rewritten by human.  Also all codes in `src/core` has been carefully checked and the others in `src` have been skimmed. More detailed instruction is on the way. 

## Overview

To simulate high-dimensional complex dynamical systems, one idea is to find an effective dynamical equation on a coarser grid. The Mori–Zwanzig formalism is well suited to addressing this question. More precisely, suppose we have a dynamical system with its time evolution described by the following differential equation for the state vector $u\in\Gamma$: 

$$
\dot{u}(t, x) = f(u(t, x))
$$

Then, one can show that the evolution law for any observable $g: \Gamma \to \mathbb{R}$ in this dynamical system can be constructed on any projected subspace $\mathcal{P}\Gamma$ of the full state space $\Gamma$, where $\mathcal{P}:\Gamma \to \Gamma$. In Mori-Zwanzig formalism, the exact equation of motion (for demonstration, time is assumed to be discrete) is given below: 

$$
\mathsf{g}(t+\Delta t, x) = \sum_{l\geq 0}\Omega^{(l)} \mathsf{P}\mathsf{g}( t-l\Delta t, x) + W(t)
$$

where $\mathsf{g}:= g\circ u$, $\mathsf{P}\mathsf{g}:= g\circ \mathcal{P}\circ u$, and $W(t)$ includes all of the impact on the observable from the orthogonal subspace. The Kernel, $\Omega^{(l)}$, can either be derived analytically from the original differential equation of the state vector, which is often quite hard, or numerically from a data-driven approach mentioned in the paper at [here](https://doi.org/10.1137/21M1401759). If one only cares about the observables in the subspace $\mathcal{P}\Gamma$, then the last term in the above equation can be dropped, which gives:

$$
\mathsf{P}\mathsf{g}(t+\Delta t, x) = \sum_{l\geq 0}\Omega^{(l)} \mathsf{P}\mathsf{g}(t-l\Delta t, x)
$$

This is all we need to know about Mori-Zwanzig formalism. The project looks particularly the case where the projection $\mathcal{P}$ transforms a state vector $u(t, x)$ on a fine grid into a state vector $u(t, \hat{x})$ on a coarser grid. This projection amounts to place a sharp cutoff on the Fourier modes of the original state vector. On the coarser grid, we also adopt Koopman operator theory for describing the dynamics so that the important question for us is what are the important (or relevant) observables on the coarser grid. Discovery of these observables is then where we think that a large language model can do smartly and automatically. 

There are two ways to use llm to discover these observables in the project: (i) real-time reinforcement learning for rewarding good answers, see the pipeline in `notebooks/02_llm_pipeline`, and (ii) adapted llm-sr method from `deep-symbolic-mathematics/LLM-SR`, see the pipeline in `notebooks/03_llm_sr`. The first method can run on small language model but it is quite expensive and we have not yet make it well behaved so far. The second method replies on the prior knowledge of language model so its performance is better on large language model and several okay answers can already be discovered if one call the model through an online api. However, both methods require a good reward function. We plan to freeze the development of the coding for this project for a while and focus on understanding what makes a reward function good. 

## Example

Here we show how Mori-Zwanzig's effective theory with a good choice of basis is going to help simulations of 1D Burgers' equation, 

$$
\partial_t u + u \partial_x u = \nu \partial_x^2 u
$$

In `experiments/01_burgers_rom`, we work on Burgers's equation at low viscosity ($\nu = 0.01$) on a grid of 1024 points with time $t\in [0, 2]$ and space $x\in [0, 2\pi)$. The initial condition comes from a three-parameter family 

$$
u_0 = a\sin x + b\cos 2x + c
$$

It is well-known that Burgers' equation is non-linear and admits a solution in a shape of a shock wave, which is hard to simulate efficiently. 

![The shock wave](experiments/01_burgers_rom/figures/shock_formation.png)

We have tried five different approximation methods for simulating the shock wave, which are POD-Galerkin, OpInf, DLRA, FNO, and **MZ**, and one exact method, FOM. 

| method | idea |
|---|---|
| POD-Galerkin | Galerkin projection of Burgers' equation onto the leading POD modes<sup>1</sup> |
| OpInf | The same form of equation as POD-Galerkin, with unknown coefficients inferred from training trajectories |
| DLRA | Galerkin projection of Burgers' equation onto the leading time-dependent modes<sup>2</sup> |
| FNO | a Fourier neural operator to learn $u(t)\to u(t+\Delta t)$. Note that the grid has 256 points only, not 1024 points! |
| **MZ** | Mori-Zwanzig formulation in Overview with $\mathsf{g} = (u, u^2, u^3)$ as Koopman observables<sup>3</sup> |

- *<sup>1</sup> POD modes are obtained by keeping the most important $r$ directions in the SVD decomposition of a sample data matrix.*
- *<sup>2</sup> Modes obtained in the same way as POD modes at the initial time, and then they are forced to evolve by Burgers' equation*
- *<sup>3</sup> From our test, the cubic term is necessary to form an approximately invariant subspace in Koopman operator theory, though there is no cubic term in Burgers' equation*



The following plot shows the accuracy and efficiency of these methods, accross different expressive power, controlled by the rank --- roughly speaking, the number of degrees of freedom kept in the approximation method.

![accuracy against online cost](experiments/01_burgers_rom/figures/accuracy_vs_online_cost.png)

**MZ** method is the method we are promoting in this project. Here are some advantages it has: 

1. MZ is the method that keeps the best balance of accuracy and efficiency among all of the *non-neural* methods while increasing its expressive power, as can be seen from the plot;
2. MZ is data-driven and has a clear physical interpretation. 

Reading from the plot, FNO seems to be a better method than MZ. However, one has to keep in mind that FNO method is running on a grid of 256 points. Compared with MZ method of rank 256, it sacrifices the accuracy for speed. Moreover, it is a black box and loses the interpretability. Given that accuracy and interpretability is quite important in industrial application contexts, we suggest MZ method as a favorable alternative.

In fact, we think it is possible to combine MZ method with FNO method. Remember that MZ method solves a differential equation on a coarse grid that are derived from Burgers' equation from Mori-Zwanzig formalism. One can actually use that differential equation as a loss function to train a neural network on the coarse grid (256 points) to further boost up the computation powers. This idea is worth trying. 

## Known issues

Currently I have just made the whole pipeline okay to run. There are many simplifications in the code. Feel free to leave comments. 

Here are issues I have identified so far: 

1. BlockCutoffFilter always drops the Nyquist mode
2. The time step for inferring Mori Kernel is always 1
3. The definition of the inner product between operators must be carefully chosen according to the measure in the dynamic process.
4. The current RL framework may be replaced by others.
5. StochasticRNN may be also replaced by some other structures of NN with stochastics. 
6. The balance between the accuracy, speed, and penalty must be carefully taken for designing a better reward. 
7. Other RG flow based reward functions
8. RG flow in demo is assumed to be a straight line to the extrapolate level, in general, this cannot be true. Consider to use a diffusion model. 
9. There is a repeated computation in getting the operator_shares. For now, since the reward function is temporary, we keep the current version. 
10. Currently, the llm will understand Du as the x direction derivative of u and u is only supported on 1D lattice. 
11. Also, the model built for capturing orthogonal dynamics support 1D lattice only. 
12. Currently, the demo are tested on periodic boundary conditions. We may need other methods to treat a more general boundary conditions. 
13. The network for orthogonal_dynamics may also change depending on need. 