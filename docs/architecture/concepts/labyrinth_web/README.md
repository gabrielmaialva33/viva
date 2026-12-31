# Labyrinth Web Visualization Concept

Concept for a web view of the labyrinth using Phoenix LiveView.

## Files

- `labyrinth_live.ex` - LiveView with real-time PubSub
- `labyrinth_renderer.js` - SNES-style canvas renderer

## Key Concepts

### Visual
- Canvas with 8x8 tiles (SNES resolution)
- CRT scanlines overlay
- Agent with a glow effect (shadowBlur)

### Colors
```
WALL = #FF0000 (red)
PATH = #00FF00 (green)
CORE = #FFFFFF (white)
AGENT = #FFFFFF + glow
```

### Real-time
- PubSub subscribe to "world:updates"
- `:observer_moved` -> update agent position
- `:universe_reset` -> redraw entire labyrinth (Big Bounce)

### Controls
- WASD / Arrow keys -> Observer.move(direction)

## Future Use

To reimplement:
1. `mix phx.new viva_web --umbrella`
2. Copy these files
3. Add the PubSub config
4. Create the `/labyrinth` route
