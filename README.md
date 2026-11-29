# slime

Real-time 3D SPH fluid simulation with a smooth Marching Cubes surface.

## Features

- SPH fluid simulation with fixed time steps
- Apple Metal compute backend on macOS
- NVIDIA CUDA compute backend on Windows and Linux
- Marching Cubes surface extracted from a `64 x 64 x 64` scalar grid
- Two-pass scalar field smoothing and opaque rendering with a depth prepass
- OpenGL rendering with GLFW

The macOS build runs the particle simulation on Metal. Other platforms run the
same simulation logic on CUDA. Both backends use the same particle count,
physical constants, integration rules, CPU Marching Cubes extraction, shaders,
and rendering path.

## Architecture

```mermaid
flowchart TB
    App["Application · main.cpp"] --> Engine["Engine"]
    Engine --> Renderer["Renderer<br/>GLFW window and frame loop"]
    Input["Keyboard and mouse"] -->|GLFW polling and callbacks| Camera["Camera"]
    Camera -->|View, projection, and position| Renderer
    Renderer -->|Fixed updates, camera state, and render calls| Slime["SlimePortable<br/>Fluid world object"]
    Renderer -->|Camera state and render calls| Plane["Plane<br/>Ground world object"]

    Slime -->|Update · fixed 1/60 s step| SPH["PortableSPHSimulator<br/>CPU-side backend orchestration"]

    subgraph Simulation["GPU · Particle Simulation"]
        Metal["Metal · macOS"]
        CUDA["CUDA · Windows / Linux"]
    end

    SPH -->|Selected by CMake| Metal
    SPH -->|Selected by CMake| CUDA
    Metal -->|Shared-buffer read after completion| Positions["CPU particle positions"]
    CUDA -->|Device-to-host copy| Positions

    subgraph Surface["CPU · PortableMarchingCubes · Every 3 simulation steps"]
        Field["64 × 64 × 64 scalar field<br/>Particle contributions and smoothing"]
        MC["Marching Cubes extraction<br/>Triangle positions and normals"]
        Field --> MC
    end

    Positions --> Field
    MC -->|Upload via SlimePortable| VBO["OpenGL vertex buffer"]

    subgraph Graphics["GPU · OpenGL 3.3"]
        VBO --> Draw["slime.vert / slime.frag<br/>Depth prepass and shaded fluid surface"]
        GroundDraw["plane.vert / plane.frag<br/>Ground draw"]
    end

    Slime -->|Uniforms and draw calls| Draw
    Plane -->|Geometry, uniforms, and draw call| GroundDraw
    Draw --> Display["GLFW buffer swap<br/>VSync display"]
    GroundDraw --> Display
```

CMake selects one SPH backend at build time. Both backends simulate 4,096
particles, computing density, pressure, forces, and integration before exposing
particle positions to the CPU after each step. `SlimePortable` rebuilds and
uploads the surface every three simulation steps (nominally 20 Hz), or on any
step when the existing mesh is empty. `Renderer` forwards camera state and calls
each world object's render method; the objects set uniforms and issue their own
OpenGL draw calls. The ground is drawn before the fluid, followed by a buffer swap.

## Requirements

- CMake 3.18 or newer
- C and C++17 compilers
- Git submodules initialized
- OpenGL 3.3 support and OpenGL development libraries
- macOS: Xcode command-line tools and a Metal-capable Mac
- Windows and Linux: NVIDIA GPU and CUDA Toolkit
- Linux: GLFW's X11 and Wayland development dependencies (both backends are
  enabled by default), including `pkg-config` and `wayland-scanner`

## Clone

```bash
git clone --recursive https://github.com/awaiyuki/slime.git
cd slime
```

For an existing clone:

```bash
git submodule update --recursive --init
```

## Build And Run

Run the executable from its output directory: shaders are loaded relative to
the current working directory, and CMake copies them to `shaders/` beside the
executable.

macOS and Linux (single-configuration generators such as Unix Makefiles or Ninja):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cd build
./slime
```

Windows (Visual Studio generator):

```powershell
cmake -S . -B build
cmake --build build --config Release
cd build\Release
.\slime.exe
```

## Controls

- `W`, `A`, `S`, `D`: Move camera
- Mouse: Look around
- Scroll: Zoom
- `C`: Toggle background color
- `Escape`: Release cursor
- `F`: Capture cursor

Camera movement and mouse look require a captured cursor (enabled at startup).
Scroll changes the camera field of view, including while the cursor is released.

## Current Limitations

- The Metal and CUDA SPH kernels currently use an all-pairs neighbor search.
- Marching Cubes extraction currently runs on the CPU.

## Timing

- Rendering requests VSync with a swap interval of 1; actual frame rate depends
  on rendering cost and the display environment.
- Fluid simulation uses a fixed `1/60 s` time step (nominally `60 Hz`).
- Frame delta time is clamped to `0.05 s`, and the loop caps simulation catch-up
  at four steps per rendered frame. Excess accumulated time is discarded if the
  cap is reached, so simulation time can fall behind wall-clock time under load.
- The Marching Cubes surface is rebuilt every three simulation steps (nominally
  `20 Hz`), or on any step when the existing mesh is empty.

## Acknowledgements

AI assistance was utilized for simulation and rendering debugging, performance optimization, and porting the simulation backend to Apple Metal.
