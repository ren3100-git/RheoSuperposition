import tkinter as tk
from tkinter import messagebox, ttk

from ..templates import CurveTemplate, Variable


class TemplateEditor(tk.Toplevel):
    def __init__(self, parent, template, condition_name, condition_unit, apply):
        super().__init__(parent)
        self.title("Edit custom template")
        self.transient(parent)
        self.grab_set()
        self.apply = apply
        self.rows = []
        self.name = tk.StringVar(self, template.name if template else "Custom")
        self.condition = tk.StringVar(self, condition_name)
        self.unit = tk.StringVar(self, condition_unit)
        self.dynamic = tk.BooleanVar(self, bool(template and template.dynamic))
        self.x = tk.IntVar(self, -1)
        self.horizontal = tk.IntVar(self, -1)

        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        for row, (label, variable) in enumerate((("Template name", self.name),
                                                 ("Condition name", self.condition),
                                                 ("Condition unit", self.unit))):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=variable).grid(row=row, column=1, sticky="ew")
        ttk.Checkbutton(body, text="Dynamic viscoelasticity (horizontal fit uses G2/G1)",
                        variable=self.dynamic, command=self.update_horizontal).grid(
                            row=3, columnspan=2, sticky="w", pady=5)
        ttk.Label(body, text="Use the column names in header row 2. Use $G_{p}$ for subscripts.",
                  wraplength=560).grid(row=4, columnspan=2, sticky="w")
        table = ttk.Frame(body)
        table.grid(row=5, columnspan=2, sticky="ew", pady=6)
        self.table = table
        for column, label in enumerate(("Column", "Display label", "Unit", "X axis", "Plot Y", "Fit X", "Fit Y", "")):
            ttk.Label(table, text=label).grid(row=0, column=column, padx=3)
        variables = template.variables if template else (Variable("t", "$t$", "s"), Variable("G", "$G(t)$", "Pa"))
        for index, variable in enumerate(variables):
            self.add_row(variable, template)
            if (template and variable.name == template.x) or (not template and index == 0):
                self.x.set(index)
            if (template and variable.name == template.horizontal) or (not template and index == 1):
                self.horizontal.set(index)
        buttons = ttk.Frame(body)
        buttons.grid(row=6, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="Add variable", command=self.add_row).pack(side="left")
        ttk.Button(buttons, text="Apply template", command=self.submit).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=6)

    def add_row(self, variable=None, template=None):
        index = len(self.rows)
        row = index + 1
        variable = variable or Variable("")
        fields = [tk.StringVar(self, value) for value in (variable.name, variable.label, variable.unit)]
        plotted = tk.BooleanVar(self, variable.name in template.y if template else variable.name == "G")
        vertical = tk.BooleanVar(self, variable.name in template.vertical if template else variable.name == "G")
        widgets = [ttk.Entry(self.table, textvariable=field, width=width)
                   for field, width in zip(fields, (13, 17, 9))]
        horizontal = ttk.Radiobutton(self.table, variable=self.horizontal, value=index)
        widgets.extend((ttk.Radiobutton(self.table, variable=self.x, value=index),
                        ttk.Checkbutton(self.table, variable=plotted), horizontal,
                        ttk.Checkbutton(self.table, variable=vertical),
                        ttk.Button(self.table, text="Remove", command=lambda: self.remove_row(index))))
        for column, widget in enumerate(widgets):
            widget.grid(row=row, column=column, padx=3, pady=2)
        self.rows.append((fields, plotted, vertical, horizontal, widgets))
        self.update_horizontal()

    def remove_row(self, index):
        for widget in self.rows[index][-1]:
            widget.destroy()
        self.rows[index] = None

    def update_horizontal(self):
        for row in self.rows:
            if row is not None:
                row[3].state(["disabled"] if self.dynamic.get() else ["!disabled"])

    def submit(self):
        try:
            variables = {index: Variable(*(field.get().strip() for field in row[0]))
                         for index, row in enumerate(self.rows) if row is not None}
            template = CurveTemplate(
                name=self.name.get().strip(), variables=tuple(variables.values()),
                x=variables[self.x.get()].name if self.x.get() in variables else "",
                y=tuple(v.name for i, v in variables.items() if self.rows[i][1].get()),
                horizontal=variables[self.horizontal.get()].name if self.horizontal.get() in variables else "",
                vertical=tuple(v.name for i, v in variables.items() if self.rows[i][2].get()),
                condition_name=self.condition.get().strip(), condition_unit=self.unit.get().strip(),
                dynamic=self.dynamic.get(),
            )
        except ValueError as exc:
            messagebox.showerror("Invalid template", str(exc), parent=self)
            return
        self.apply(template)
        self.destroy()
