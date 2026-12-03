"""Local file picker for HEM-Path single and batch inference."""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .inference import DEFAULT_WEIGHTS, Pair, batch_pairs, run_pairs


def main():
    root = tk.Tk()
    root.title("HEM-Path · H&E / MPM 图像融合")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky="nsew")
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(7, weight=1)

    mode = tk.StringVar(value="单对")
    device = tk.StringVar(value="auto")
    tile_size = tk.StringVar(value="512")
    output = tk.StringVar()
    he, mpm, folder = (tk.StringVar() for _ in range(3))
    weights = tk.StringVar(value=str(DEFAULT_WEIGHTS.resolve()) if DEFAULT_WEIGHTS.is_file() else "")

    def path_row(row, title, variable, choose):
        label = ttk.Label(frame, text=title)
        label.grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(frame, textvariable=variable, width=54)
        entry.grid(row=row, column=1, sticky="ew", padx=8)

        def browse():
            selected = choose()
            if selected:
                variable.set(selected)

        button = ttk.Button(frame, text="浏览…", command=browse)
        button.grid(row=row, column=2, sticky="ew")
        return label, entry, button

    ttk.Label(frame, text="模式").grid(row=0, column=0, sticky="w")
    selector = ttk.Combobox(frame, textvariable=mode, values=("单对", "批量"), state="readonly")
    selector.grid(row=0, column=1, sticky="w", padx=8)
    path_row(1, "模型权重", weights,
             lambda: filedialog.askopenfilename(filetypes=[("HEM-Path NPZ", "*.npz")]))
    single = path_row(2, "H&E 图像", he, filedialog.askopenfilename)
    single += path_row(3, "MPM 图像", mpm, filedialog.askopenfilename)
    multi = path_row(4, "配对数据目录", folder, filedialog.askdirectory)
    path_row(5, "输出位置", output, lambda: filedialog.askdirectory() if mode.get() == "批量"
             else filedialog.asksaveasfilename(defaultextension=".png",
                                              filetypes=[("PNG", "*.png"), ("TIFF", "*.tif")]))

    def refresh(*_):
        output.set("")
        visible, hidden = (multi, single) if mode.get() == "批量" else (single, multi)
        for widget in hidden:
            widget.grid_remove()
        for widget in visible:
            widget.grid()

    mode.trace_add("write", refresh)
    refresh()
    options = ttk.Frame(frame)
    options.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(10, 8))
    ttk.Label(options, text="设备").pack(side="left")
    ttk.Combobox(options, textvariable=device, values=("auto", "cpu", "cuda"),
                 state="readonly", width=8).pack(side="left", padx=(4, 15))
    ttk.Label(options, text="分块大小").pack(side="left")
    ttk.Combobox(options, textvariable=tile_size, values=("512", "256", "128"),
                 state="readonly", width=8).pack(side="left", padx=4)
    log = tk.Text(frame, height=9, width=64, state="disabled")
    log.grid(row=7, column=0, columnspan=3, sticky="nsew")
    events = Queue()
    running = False

    def start():
        nonlocal running
        selected = [folder.get()] if mode.get() == "批量" else [he.get(), mpm.get()]
        if not all(selected + [weights.get(), output.get()]):
            messagebox.showerror("路径不完整", "请选择权重、输入和输出位置。")
            return
        paths = list(map(Path, selected))
        out, checkpoint = Path(output.get()), Path(weights.get())
        chosen_device, tile = device.get(), int(tile_size.get())
        running = True
        button.configure(state="disabled")

        def work():
            try:
                pairs = batch_pairs(paths[0], out) if len(paths) == 1 else [Pair(*paths, out)]
                run_pairs(pairs, checkpoint, chosen_device, tile, log=lambda line: events.put(("log", line)))
                events.put(("done", "融合完成"))
            except (ValueError, RuntimeError, OSError) as exc:
                events.put(("error", str(exc)))

        Thread(target=work, daemon=True).start()

    def poll():
        nonlocal running
        try:
            while True:
                kind, line = events.get_nowait()
                log.configure(state="normal")
                log.insert("end", line + "\n")
                log.see("end")
                log.configure(state="disabled")
                if kind != "log":
                    running = False
                    button.configure(state="normal")
                    if kind == "error":
                        messagebox.showerror("融合失败", line)
        except Empty:
            pass
        root.after(100, poll)

    def close():
        if not running or messagebox.askyesno("融合进行中", "关闭窗口会停止本次融合。确定关闭？"):
            root.destroy()

    button = ttk.Button(options, text="开始融合", command=start)
    button.pack(side="right")
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
