# 🎬 Your films & animations live here

Drop media files into this folder and point the notebook's 🎬 cells at them.

## Recommended formats

| Format | Works in Jupyter? | Notes |
|---|---|---|
| `.mp4` (H.264) | ✅ best choice | plays in JupyterLab, VS Code, nbviewer, exported HTML |
| `.webm` | ✅ | also fine |
| `.gif` | ✅ | use for short clips (< ~10 MB, otherwise slow to load) |
| `.mov` | ⚠️ often blocked | convert first: `ffmpeg -i film.mov -c:v libx264 -pix_fmt yuv420p film.mp4` |
| `.avi` / `.mkv` | ❌ browser can't play | convert to `.mp4` as above |

## Naming convention (used by the notebook placeholders)

```
films/01_material_production.mp4   ← 🎬 cell "Film slot 1"
films/02_lab_measurement.mp4       ← 🎬 cell "Film slot 2"
films/example_ising_quench.gif     ← working example (already in the repo)
```

Any other name works too — just edit the `FILM = Path(...)` line in the cell.

## How the notebook embeds them

- **Code cells** (marked 🎬) use `IPython.display.Video(..., embed=True)` —
  the video is embedded into the notebook so it travels with the `.ipynb`.
- **Markdown cells** can use plain HTML: `<video controls src="films/x.mp4" width="760"></video>`
- **GIFs** display directly with `IPython.display.Image`.

Full recipes are in the notebook's last section
("How to add your own films & animations").

## Git note

`.mp4/.mov/.webm` files are **git-ignored** here so large videos never bloat
the repository. Keep them locally when presenting, or force-add a small one
with `git add -f films/your_clip.mp4`.
