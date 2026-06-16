"""
Практична робота 3 — система нечіткого керування (Python / scikit-fuzzy).

GUI: зліва — пункти завдання методички з результатами; справа — введення варіанту/значень і графіки.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

try:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except ImportError as e:
    print("Не вистачає бібліотек. У терміналі виконай у цій теці:", file=sys.stderr)
    print("  python -m pip install -r requirements.txt", file=sys.stderr)
    print("Деталі:", e, file=sys.stderr)
    sys.exit(1)

from fuzzy_systems import VARIANTS, journal_variant, run_inference

TASK_TITLES = [
    "1. Опис предметної області, вхідні/вихідні змінні",
    "2. Мета функціонування системи керування",
    "3. Діапазони значень змінних",
    "4. Правила функціонування системи",
    "5. Створення системи нечіткого виведення (scikit-fuzzy)",
    "6. Дослідження на різних вхідних даних",
    "7. Аналіз результатів (метрики / тестові точки)",
    "8. Висновки (чернетка для звіту)",
]


def _format_ranges(spec) -> str:
    lines = ["Вхідні змінні:"]
    for inp in spec.inputs:
        lines.append(f"  • {inp.label}: [{inp.low}; {inp.high}], терми ({len(inp.terms)}): {', '.join(inp.terms)}")
    lines.append("Вихідні змінні:")
    for out in spec.outputs:
        lines.append(f"  • {out.label}: [{out.low}; {out.high}], терми ({len(out.terms)}): {', '.join(out.terms)}")
    return "\n".join(lines)


def _build_task_lines(variant: int, inputs: dict[str, float], outputs: dict[str, float], test_results: list[str]) -> list[str]:
    spec = VARIANTS[variant]
    inp_lines = ", ".join(f"{inp.label} = {inputs[inp.key]:.4g}" for inp in spec.inputs)
    out_lines = ", ".join(f"{out.label} = {outputs[out.key]:.4g}" for out in spec.outputs)

    blocks: list[str] = []
    for i, title in enumerate(TASK_TITLES):
        blocks.append("═" * 44)
        blocks.append(title)
        blocks.append("─" * 44)
        if i == 0:
            blocks.append(f"Тема (варіант {variant}): {spec.title}")
            blocks.append(spec.description)
            blocks.append(f"Входи: {len(spec.inputs)}, виходи: {len(spec.outputs)}.")
        elif i == 1:
            blocks.append(spec.goal)
        elif i == 2:
            blocks.append(_format_ranges(spec))
        elif i == 3:
            blocks.extend(f"  {r}" for r in spec.rules_text)
        elif i == 4:
            blocks.append("Реалізація: бібліотека scikit-fuzzy (аналог Fuzzy Logic Toolbox у MATLAB).")
            blocks.append("Тип системи: Mamdani, AND=min, OR=max, дефазифікація: centroid.")
            blocks.append("Функції належності: трикутні (trimf); база правил — у модулі fuzzy_systems.py.")
        elif i == 5:
            blocks.append(f"Поточні входи: {inp_lines}")
            blocks.append(f"Результат дефазифікації: {out_lines}")
            blocks.extend(test_results)
        elif i == 6:
            blocks.append("Додаткові тестові точки (автоматично):")
            blocks.extend(test_results)
            blocks.append("Графіки функцій належності та поверхні виведення — справа у вікні.")
        else:
            blocks.append("За методичкою висновки пишете у звіті самостійно.")
            blocks.append("Чернетка від програми:")
            blocks.append(
                f"  » Для варіанту «{spec.title}» при {inp_lines} "
                f"нечіткий регулятор видав {out_lines}. "
                "Порівняйте з очікуваною логікою правил і додайте скріншоти графіків у звіт."
            )
        blocks.append("")
    return blocks


def _extra_test_points(variant: int) -> list[dict[str, float]]:
    spec = VARIANTS[variant]
    tests: list[dict[str, float]] = []
    if len(spec.inputs) == 1:
        inp = spec.inputs[0]
        for frac in (0.2, 0.5, 0.8):
            tests.append({inp.key: inp.low + frac * (inp.high - inp.low)})
    else:
        i0, i1 = spec.inputs[0], spec.inputs[1]
        combos = [(0.25, 0.25), (0.5, 0.5), (0.75, 0.25)]
        for a, b in combos:
            tests.append(
                {
                    i0.key: i0.low + a * (i0.high - i0.low),
                    i1.key: i1.low + b * (i1.high - i1.low),
                }
            )
    return tests


def _vars_by_label(system) -> tuple[dict[str, object], dict[str, object]]:
    antecedents = {a.label: a for a in system.antecedents}
    consequents = {c.label: c for c in system.consequents}
    return antecedents, consequents


def _plot_membership(fig: Figure, variant: int) -> None:
    spec = VARIANTS[variant]
    system = spec.builder()
    antecedents, consequents = _vars_by_label(system)

    n_in = len(spec.inputs)
    n_out = len(spec.outputs)
    n_rows = n_in + n_out
    fig.clear()
    row = 1
    for inp in spec.inputs:
        ax = fig.add_subplot(n_rows, 1, row)
        ant = antecedents[inp.key]
        for term in inp.terms:
            ax.plot(ant.universe, ant[term].mf, label=term)
        ax.set_title(f"Вхід: {inp.label}")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.3)
        row += 1
    for out in spec.outputs:
        ax = fig.add_subplot(n_rows, 1, row)
        con = consequents[out.key]
        for term in out.terms:
            ax.plot(con.universe, con[term].mf, label=term)
        ax.set_title(f"Вихід: {out.label}")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.3)
        row += 1
    fig.tight_layout()


def _plot_surface(fig: Figure, variant: int) -> None:
    spec = VARIANTS[variant]
    fig.clear()
    if len(spec.inputs) < 2:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Поверхня виведення\n(потрібно ≥ 2 входи)", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return

    i0, i1 = spec.inputs[0], spec.inputs[1]
    out_key = spec.outputs[0].key
    x = np.linspace(i0.low, i0.high, 25)
    y = np.linspace(i1.low, i1.high, 25)
    xg, yg = np.meshgrid(x, y)
    zg = np.zeros_like(xg)
    for r in range(xg.shape[0]):
        for c in range(xg.shape[1]):
            outs, _ = run_inference(variant, {i0.key: float(xg[r, c]), i1.key: float(yg[r, c])})
            zg[r, c] = outs[out_key]

    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xg, yg, zg, cmap="viridis", alpha=0.85)
    ax.set_xlabel(i0.label)
    ax.set_ylabel(i1.label)
    ax.set_zlabel(spec.outputs[0].label)
    ax.set_title(f"Поверхня виведення — варіант {variant}")
    fig.tight_layout()


def _save_plots(out_dir: Path, variant: int, inputs: dict[str, float]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mf_path = out_dir / f"variant{variant}_membership.png"
    sf_path = out_dir / f"variant{variant}_surface.png"

    fig1 = plt.figure(figsize=(8, 6))
    _plot_membership(fig1, variant)
    fig1.savefig(mf_path, dpi=120, bbox_inches="tight")
    plt.close(fig1)

    fig2 = plt.figure(figsize=(7, 5))
    _plot_surface(fig2, variant)
    fig2.savefig(sf_path, dpi=120, bbox_inches="tight")
    plt.close(fig2)
    return mf_path, sf_path


def run_console(variant: int, inputs: dict[str, float], out_dir: Path) -> None:
    outputs, _ = run_inference(variant, inputs)
    test_lines: list[str] = []
    for pt in _extra_test_points(variant):
        o, _ = run_inference(variant, pt)
        parts_in = ", ".join(f"{k}={v:.3g}" for k, v in pt.items())
        parts_out = ", ".join(f"{k}={v:.3g}" for k, v in o.items())
        test_lines.append(f"  {parts_in} → {parts_out}")
    lines = _build_task_lines(variant, inputs, outputs, test_lines)
    mf, sf = _save_plots(out_dir, variant, inputs)
    lines.append(f"Збережено графіки: {mf}")
    lines.append(f"                  {sf}")
    for ln in lines:
        print(ln)


class Pr3App:
    def __init__(self, variant: int, journal: int | None, out_dir: Path) -> None:
        import tkinter as tk
        from tkinter import scrolledtext, ttk

        self.tk = tk
        self.ttk = ttk
        self.variant = variant
        self.journal = journal
        self.out_dir = out_dir
        self.input_vars: dict[str, tk.StringVar] = {}

        self.root = tk.Tk()
        self.root.title("Практична робота 3 — нечітке керування (Python)")
        self.root.geometry("1280x720")
        self.root.minsize(960, 560)

        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=6)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        left = tk.Frame(paned)
        tk.Label(left, text="Пункти завдання (методичка)", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=6, pady=4)
        self.task_list = tk.Listbox(left, font=("Segoe UI", 10), height=8, exportselection=False)
        for t in TASK_TITLES:
            self.task_list.insert(tk.END, t)
        self.task_list.pack(fill=tk.X, padx=6, pady=2)
        self.task_list.bind("<<ListboxSelect>>", self._on_task_select)

        self.text = scrolledtext.ScrolledText(left, wrap="word", font=("Consolas", 10))
        self.text.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        paned.add(left, minsize=380)

        right = tk.Frame(paned)
        ctrl_frame = tk.LabelFrame(right, text="Параметри", font=("Segoe UI", 10, "bold"))
        ctrl_frame.pack(fill=tk.X, padx=6, pady=6)

        row0 = tk.Frame(ctrl_frame)
        row0.pack(fill=tk.X, padx=8, pady=4)
        tk.Label(row0, text="Номер з журналу:").pack(side=tk.LEFT)
        self.journal_var = tk.StringVar(value=str(journal or ""))
        je = tk.Entry(row0, textvariable=self.journal_var, width=8)
        je.pack(side=tk.LEFT, padx=4)
        tk.Button(row0, text="→ варіант", command=self._apply_journal).pack(side=tk.LEFT, padx=4)

        tk.Label(row0, text="  Варіант (1–10):").pack(side=tk.LEFT, padx=(12, 0))
        self.variant_var = tk.StringVar(value=str(variant))
        vc = ttk.Combobox(row0, textvariable=self.variant_var, values=[str(i) for i in range(1, 11)], width=4, state="readonly")
        vc.pack(side=tk.LEFT, padx=4)
        vc.bind("<<ComboboxSelected>>", lambda e: self._rebuild_inputs())

        self.inputs_frame = tk.Frame(ctrl_frame)
        self.inputs_frame.pack(fill=tk.X, padx=8, pady=4)

        btn_row = tk.Frame(ctrl_frame)
        btn_row.pack(fill=tk.X, padx=8, pady=6)
        tk.Button(btn_row, text="Обчислити", command=self.compute, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        tk.Button(btn_row, text="Закрити", command=self.root.destroy).pack(side=tk.RIGHT)

        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        self.tab_mf = tk.Frame(nb)
        self.tab_sf = tk.Frame(nb)
        nb.add(self.tab_mf, text="Функції належності")
        nb.add(self.tab_sf, text="Поверхня виведення")

        self.fig_mf = Figure(figsize=(6.5, 5.5), dpi=100)
        self.canvas_mf = FigureCanvasTkAgg(self.fig_mf, master=self.tab_mf)
        self.canvas_mf.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_sf = Figure(figsize=(6.5, 5.5), dpi=100)
        self.canvas_sf = FigureCanvasTkAgg(self.fig_sf, master=self.tab_sf)
        self.canvas_sf.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        paned.add(right, minsize=520)

        self._rebuild_inputs()
        self.compute()

    def _apply_journal(self) -> None:
        try:
            n = int(self.journal_var.get().strip())
        except ValueError:
            return
        v = journal_variant(n)
        self.variant_var.set(str(v))
        self._rebuild_inputs()
        self.compute()

    def _rebuild_inputs(self) -> None:
        for w in self.inputs_frame.winfo_children():
            w.destroy()
        self.input_vars.clear()
        try:
            variant = int(self.variant_var.get())
        except ValueError:
            variant = 1
        self.variant = variant
        spec = VARIANTS[variant]
        tk = self.tk
        tk.Label(self.inputs_frame, text=f"Тема: {spec.title}", font=("Segoe UI", 10, "italic")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )
        for i, inp in enumerate(spec.inputs, start=1):
            tk.Label(self.inputs_frame, text=inp.label).grid(row=i, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(inp.default))
            self.input_vars[inp.key] = var
            tk.Entry(self.inputs_frame, textvariable=var, width=14).grid(row=i, column=1, sticky="w", padx=6, pady=2)

    def _on_task_select(self, _event=None) -> None:
        sel = self.task_list.curselection()
        if not sel:
            return
        idx = int(sel[0])
        marker = TASK_TITLES[idx].split(".", 1)[0] + "."
        content = self.text.get("1.0", "end")
        pos = content.find(marker)
        if pos >= 0:
            self.text.see(f"1.0 + {pos} chars")

    def _read_inputs(self) -> dict[str, float]:
        spec = VARIANTS[self.variant]
        values: dict[str, float] = {}
        for inp in spec.inputs:
            raw = self.input_vars[inp.key].get().strip().replace(",", ".")
            val = float(raw)
            val = max(inp.low, min(inp.high, val))
            values[inp.key] = val
        return values

    def compute(self) -> None:
        try:
            self.variant = int(self.variant_var.get())
            inputs = self._read_inputs()
            outputs, _ = run_inference(self.variant, inputs)
        except Exception as exc:
            self.text.delete("1.0", "end")
            self.text.insert("1.0", f"Помилка обчислення:\n{exc}")
            return

        test_lines: list[str] = []
        for pt in _extra_test_points(self.variant):
            o, _ = run_inference(self.variant, pt)
            parts_in = ", ".join(f"{k}={v:.3g}" for k, v in pt.items())
            parts_out = ", ".join(f"{k}={v:.3g}" for k, v in o.items())
            test_lines.append(f"  {parts_in} → {parts_out}")

        lines = _build_task_lines(self.variant, inputs, outputs, test_lines)
        mf, sf = _save_plots(self.out_dir, self.variant, inputs)
        lines.append(f"Збережено: {mf.name}, {sf.name} у {self.out_dir}")

        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(lines))

        _plot_membership(self.fig_mf, self.variant)
        self.canvas_mf.draw()
        _plot_surface(self.fig_sf, self.variant)
        self.canvas_sf.draw()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    _gui_default = sys.platform == "win32"
    p = argparse.ArgumentParser(description="ПР3: нечітке керування (scikit-fuzzy)")
    p.add_argument("--variant", type=int, default=1, choices=range(1, 11), help="Варіант з табл. 1 (1–10)")
    p.add_argument("--journal", type=int, default=None, help="Номер з журналу → автоматичний варіант")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    p.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,
        default=_gui_default,
        help="Інтерактивне вікно (за замовч. на Windows)",
    )
    args = p.parse_args()

    variant = journal_variant(args.journal) if args.journal is not None else args.variant
    spec = VARIANTS[variant]
    default_inputs = {inp.key: inp.default for inp in spec.inputs}

    if args.gui:
        Pr3App(variant=variant, journal=args.journal, out_dir=args.out_dir).run()
    else:
        run_console(variant, default_inputs, args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Помилка запуску: {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        if sys.platform == "win32":
            try:
                import tkinter as tk
                from tkinter import messagebox

                root = tk.Tk()
                root.withdraw()
                messagebox.showerror("ПР3 — помилка", f"Не вдалося відкрити вікно:\n\n{exc}")
                root.destroy()
            except Exception:
                input("Натисніть Enter для виходу...")
        raise SystemExit(1) from exc
