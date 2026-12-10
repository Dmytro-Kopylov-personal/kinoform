# 03 — Composable Shader Layers & Stateful GPU Simulations

This document specifies the exact mathematical formulation, uniform buffer byte layout, bind-group bindings, and workgroup dispatch dimensions for every composable shader and GPU simulation in Kinoform.

---

## 1. Stackable Shader Layer (`shaderEffect.wgsl`)

- **File:** [`src/shaders/shaderEffect.wgsl`](../../src/shaders/shaderEffect.wgsl)
- **Dispatch:** `@compute @workgroup_size(8, 8)` over `960 × 540` (`120 × 68` workgroups)
- **Output:** Assigned transient `rgba16float` pool slot (`uOut`)

### Uniform Layout (`EffectUniforms` — 32 bytes)

| Byte Offset | Field | Type | Description |
|---:|---|---|---|
| `0` | `mode` | `u32` | `0..7` effect selector |
| `4` | `hasDepth` | `u32` | `1` if `depth` port wired |
| `8` | `hasFlow` | `u32` | `1` if `flow` port wired |
| `12` | `hasMask` | `u32` | `1` if `mask` port wired (spatially constrains blend with base image) |
| `16` | `strength` | `f32` | Primary intensity (`0..2`, modulatable) |
| `20` | `paramA` | `f32` | Secondary control (`0..1`, modulatable) |
| `24` | `paramB` | `f32` | Tertiary control (`0..1`, modulatable) |
| `28` | `time` | `f32` | Simulation clock in seconds |

### Eight Effect Algorithms
0. **`refract` (Phase Lens):** Computes displacement $\mathbf{d} = 0.045 s \nabla z + 0.45 p_B \mathbf{f}$ (falling back to finite-difference luminance gradients when no `DepthField` is wired) and samples RGB with chromatic multiplier $c_a = 1 + 0.45 p_A$ plus caustic rim boost proportional to $\|\nabla z\|$.
1. **`chromatic` (Prism Dispersion):** Splits RGB along radial + optical-flow vector $\Delta \mathbf{u} = 0.024 s (\mathbf{u} - 0.5) + 0.04 p_A (1.4 \mathbf{f})$.
2. **`dof` (12-Tap Vogel Bokeh):** Computes Circle of Confusion $\text{CoC} = \text{clamp}(|z - p_A|(1.8 + 2.5 p_B), 0, 1) \cdot s$, then gathers 12 golden-angle spiral taps $\theta_i = i \cdot 2.39996323$, $r_i = \sqrt{i/12}$ weighted by highlight luminance (`1 + 1.8 * max(0, luma - 0.65)`).
3. **`sobel` (Architectural Ink Edges):** 3×3 Sobel gradient fused with depth-discontinuity magnitude $\max(\|\nabla I\|, 2.4\|\nabla z\|)$ mapped onto archival paper (`#f2ede3`) and drafting ink (`#172430`).
4. **`kawase` (Diffusion / Halation):** 9-tap dual-offset Kawase kernel + highlight threshold bloom (`max(blurred - paramA, 0)`).
5. **`dither` (Bayer 4×4 Optical Print):** Ordered 4×4 Bayer threshold matrix quantizing RGB or blending into cobalt/paper risograph halftone (`paramB`).
6. **`normalMap` (Depth Surface Relief):** Reconstructs surface normal $\mathbf{n} = \text{normalize}(-k\,\partial z/\partial x,\,-k\,\partial z/\partial y,\,1)$, shades with Blinn-Phong diffuse + specular (`pow(N·H, 28)`) from an orbiting directional light (`paramA`), or cross-fades to raw tangent-space normal visualization (`paramB`).
7. **`filmGrade` (Archival Split-Tone):** S-curve contrast, cobalt-shadow / warm-highlight split tone (`paramA`), animated temporal micro-grain (`paramB`), and radial optical vignette.

---

## 2. Two-Layer Compositor (`blendCompositor.wgsl`)

- **File:** [`src/shaders/blendCompositor.wgsl`](../../src/shaders/blendCompositor.wgsl)
- **Dispatch:** `@compute @workgroup_size(8, 8)` over `960 × 540` (`120 × 68` workgroups)
- **Effective weight:** $t = \text{clamp}(\text{mixVal} \cdot \text{mask}, 0, 1)$

| Mode | Formula | Use Case |
|---|---|---|
| `0 · over` | $\text{mix}(A, B, t)$ | Standard alpha/mask composite |
| `1 · add` | $A + B \cdot t$ | HDR luminous glow/particles/trails without clipping |
| `2 · screen` | $\text{mix}(A, 1 - (1-A)(1-B), t)$ | Optical projection & diffraction overlays |
| `3 · multiply` | $\text{mix}(A, A \cdot B, t)$ | Subtractive ink / print filter stacking |
| `4 · difference` | $\text{mix}(A, 1.6\,|A - B|, t)$ | Live A/B layer delta inspection |
| `5 · depthMerge` | $\text{mix}(A, B, \text{smoothstep}(z_0 - 0.07, z_0 + 0.07, z) \cdot t)$ | Foreground/background depth-plane split |

---

## 3. Depth Field Remap (`fieldRemap.wgsl`)

- **File:** [`src/shaders/fieldRemap.wgsl`](../../src/shaders/fieldRemap.wgsl)
- **Dispatch:** `320 × 180` (`40 × 23` workgroups) → transient `DepthField` pool slot (`461 KB`)
- Applies $v = \text{clamp}((z - \text{lo}) / (\text{hi} - \text{lo}), 0, 1)^\gamma$, optional inversion $1 - v$, and optional `posterize` step quantization.
- **Crucial detail:** Recomputes clean central finite differences $\partial v/\partial x$ and $\partial v/\partial y$ into channels `.g` and `.b` so downstream `shaderEffect(refract)` and `shaderEffect(normalMap)` immediately respond to the remapped relief!

---

## 4. 65,536-Particle Compute & Instanced Splat Simulation (`particles.wgsl`)

- **File:** [`src/shaders/particles.wgsl`](../../src/shaders/particles.wgsl)
- **Storage Buffer:** `65,536 × 32 bytes = 2,097,152 bytes (2.10 MB / 2.00 MiB)`
  ```wgsl
  struct Particle {
    posLife: vec4<f32>, // (x, y, life [0..1], seed)
    velCol:  vec4<f32>, // (vx, vy, luminance, sizeBoost)
  };
  ```
- **Three-Pass Frame Execution:**
  1. **`csFade` (`120 × 68` workgroups):** Exponentially decays `particleTrailTex[prev]` by `decay` and floors against `0.16 * frameTex` into `particleTrailTex[next]`.
  2. **`csStep` (`256` workgroups × `256` threads = `65,536`):**
     - Advects each particle by `OpticalFlow`: $\mathbf{v} \mathrel{+}= 3.2\,g_{\text{flow}}\,\mathbf{f}(\mathbf{p})$.
     - Applies tangential depth-contour swirl: $\mathbf{v} \mathrel{+}= 0.28\,k_{\text{turb}}(-\partial z/\partial y,\;\partial z/\partial x)$.
     - Applies rotational vortex dipoles around MoveNet keypoints `{0: nose, 9: left wrist, 10: right wrist}` whenever confidence $> 0.25$:
       $$\mathbf{F}_{\text{vortex}} = \frac{(-\Delta y,\;\Delta x)}{\|\Delta \mathbf{p}\|^2 + 0.004}\cdot 0.00055\,(1 + 4 v_{\text{joint}})\,g_{\text{flow}}$$
     - Adds analytic curl noise, viscous damping (`0.92`), speed clamp (`0.35`), and respawns expired particles biased toward `MaskField` foreground pixels.
  3. **`vsParticle / fsParticle` (`draw(6, 65536)`):** Renders 65,536 camera-facing quads directly into `particleTrailTex[next]` (`loadOp: 'load'`) using hardware additive blending (`srcFactor: 'one', dstFactor: 'one'`) and Gaussian disk falloff $\exp(-3.2 r^2)$ — **zero atomic write contention**.

---

## 5. 2D Eulerian Navier-Stokes & Gray-Scott Solver (`fluidSim.wgsl`)

- **File:** [`src/shaders/fluidSim.wgsl`](../../src/shaders/fluidSim.wgsl)
- **Simulation Grid:** `384 × 216 rgba16float` (`48 × 27` workgroups); final dye pass upsamples directly into the `960 × 540` transient output slot.

### Mode 0 — Incompressible Navier-Stokes (Chorin Projection)
Solves $\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\nabla p + \mathbf{F}_{\text{flow}}$ subject to $\nabla \cdot \mathbf{u} = 0$:
1. **`csAdvectVel`:** Semi-Lagrangian backtrace $\mathbf{u}^*(\mathbf{x}) = \nu\,\mathbf{u}(\mathbf{x} - 0.45\,\Delta t\,\mathbf{u}(\mathbf{x})) + 5.2\,g_{\text{force}}\,\mathbf{f}_{\text{optical}}(\mathbf{x})$, damped where `MaskField` marks a foreground obstacle.
2. **`csDivergence`:** Central difference $D_{i,j} = \tfrac{1}{2}\big((u_{i+1,j}^x - u_{i-1,j}^x) + (u_{i,j+1}^y - u_{i,j-1}^y)\big)$.
3. **`csJacobiPressure` (8 iterations ping-pong):** Solves $\nabla^2 p = D$ via $p_{i,j}^{(k+1)} = \tfrac{1}{4}\big(p_{i-1,j}^{(k)} + p_{i+1,j}^{(k)} + p_{i,j-1}^{(k)} + p_{i,j+1}^{(k)} - D_{i,j}\big)$.
4. **`csProjectVel`:** Subtracts pressure gradient $\mathbf{u} = \mathbf{u}^* - \tfrac{1}{2}\nabla p$ to enforce divergence-free swirling eddies.
5. **`csAdvectDye` + `csUpsampleDye`:** Semi-Lagrangian advection of RGB pigment at `384 × 216` seeded proportionally to local fluid speed from the live video frame, followed by a clean linear upsample (`csUpsampleDye`) into the `960 × 540` transient output slot.

### Mode 1 — Gray-Scott Reaction-Diffusion (`4 substeps/frame`)
Integrates coupled morphogen PDEs $(U, V)$:
$$\frac{\partial U}{\partial t} = D_U \nabla^2 U - UV^2 + F(1 - U), \qquad \frac{\partial V}{\partial t} = D_V \nabla^2 V + UV^2 - (F + k)V$$
with $D_U = 0.84$, $D_V = 0.42$, feed rate $F$ spatially modulated by live video luminance, kill rate $k$ modulated by `forceGain`, and continuous reagent $V$ seeding along active `OpticalFlow` motion contours. `csRenderRD` maps reagent ridges into warm archival ink and amber highlights.

---

## 6. Two-Pass Separable Fresnel Kinoform Diffraction (`fresnelOptics.wgsl`)

- **File:** [`src/shaders/fresnelOptics.wgsl`](../../src/shaders/fresnelOptics.wgsl)
- **Optical Basis:** L. B. Lesem, P. M. Hirsch, and J. A. Jordan, Jr., *"The Kinoform: A New Wavefront Reconstruction Device,"* IBM J. Res. Dev. 13(2), 150–155 (1969).

### Paraxial Fresnel Formulation
A kinoform modulates wavefront phase purely via surface optical depth $\phi(x, y) = 2\pi \cdot d_{\text{phase}} \cdot z(x, y)$, producing complex field:
$$U_0(x, y) = \sqrt{I_0(x, y)}\,e^{i\phi(x, y)}$$
Under the Fresnel paraxial approximation, free-space propagation over distance $z$ convolves $U_0$ with a 2D quadratic phase chirp that **separates cleanly into two 1D complex convolutions** ($O(2R)$ instead of $O(R^2)$, with `RADIUS = 12`, 25 taps per axis):
$$h_z(\Delta x, \Delta y) = \exp\!\left(i\frac{\pi}{\lambda z}\Delta x^2\right) \cdot \exp\!\left(i\frac{\pi}{\lambda z}\Delta y^2\right)$$

### GPU Execution
1. **`csFresnelH` (`480 × 270`):** Evaluates the complex horizontal convolution across all three RGB channels simultaneously using chromatic inverse-wavelength multipliers $k_\lambda = (1 - 0.24\,\delta,\;1.0,\;1 + 0.28\,\delta)$ (modeling 650 nm red, 532 nm green, and 460 nm blue diffraction angles), writing real and imaginary RGB components to `fresnelReTex` and `fresnelImTex` (`rgba16float`).
2. **`csFresnelV` (`960 × 540`):** Performs complex vertical multiplication $(a + ib)(c + is) = (ac - bs) + i(as + bc)$ and reconstructs diffracted optical irradiance:
   $$I_z(x, y) = \big|U_z(x, y)\big|^2 = \text{Re}(U_z)^2 + \text{Im}(U_z)^2$$
   yielding physically authentic chromatic Fresnel interference fringes around depth edges in `< 0.25 ms` on GPU.

---

## 7. Final Present & 6-Tile Contact Sheet (`contactSheet.wgsl`)

- **File:** [`src/shaders/contactSheet.wgsl`](../../src/shaders/contactSheet.wgsl)
- **Mode 0 (Fullscreen):** Applies ACES filmic tone mapping $\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14}$ to the final linear `rgba16float` graph output.
- **Mode 1 (Contact Sheet, hotkey `C`):** Renders a 3×2 plate grid with hairline borders displaying up to 6 live buffers simultaneously (`SOURCE`, `FLOW` directional hue, `DEPTH` archival ramp, `MASK` alpha, `ROI 320px`, and intermediate composable shader passes).
