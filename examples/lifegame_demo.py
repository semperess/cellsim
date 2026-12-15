import numpy as np
import matplotlib.pyplot as plt
from cellsim import GameOfLife

SHAPE = (30, 30)
grid = np.zeros(SHAPE, dtype=int)
state = {"sim": None, "running": False}

fig, ax = plt.subplots()
img = ax.imshow(grid, cmap="binary", vmin=0, vmax=1)
ax.set_title("Click = draw | SPACE = start/pause | C = clear")


def tick():
    state["sim"].step()
    img.set_data(state["sim"].state)
    fig.canvas.draw_idle()


timer = fig.canvas.new_timer(interval=100)
timer.add_callback(tick)


def on_click(event):
    if state["running"] or event.inaxes is not ax:
        return
    c = min(max(int(round(event.xdata)), 0), SHAPE[1] - 1)
    r = min(max(int(round(event.ydata)), 0), SHAPE[0] - 1)
    grid[r, c] ^= 1                       # перемикає клітинку
    img.set_data(grid)
    fig.canvas.draw_idle()


def on_key(event):
    if event.key == " ":
        if not state["running"]:
            state["sim"] = GameOfLife(SHAPE, initial_state=grid.copy())
            timer.start()
            state["running"] = True
        else:
            timer.stop()
            state["running"] = False
            grid[:] = state["sim"].state  # можна дорисовувати після паузи
    elif event.key == "c":
        timer.stop()
        state["running"] = False
        grid[:] = 0
        img.set_data(grid)
        fig.canvas.draw_idle()


fig.canvas.mpl_connect("button_press_event", on_click)
fig.canvas.mpl_connect("key_press_event", on_key)
plt.show()