import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from ..simulation import SimulationManager
from ..engine import EngineConfig
from ..drivers import LogisticDriver, EconomicDriver, TechnologyDriver

class CEMGui:
    def __init__(self, root):
        self.root = root
        self.root.title("CEM 0.1: Advanced Demographic & Economic Simulator")
        self.root.geometry("1200x800")

        self.setup_ui()

    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Sidebar for parameters
        sidebar = ttk.LabelFrame(main_frame, text="Parameters", padding="10")
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        self.params = {}
        self.add_param(sidebar, "Initial Pop (Billion)", "initial_pop", "8.1")
        self.add_param(sidebar, "Sim Years", "years", "200")
        self.add_param(sidebar, "H-Midpoint Year", "h_midpoint", "80")
        self.add_param(sidebar, "H-Growth Rate", "h_growth", "0.06")
        self.add_param(sidebar, "Econ Sensitivity", "econ_sens", "0.05")
        self.add_param(sidebar, "Tech Growth", "tech_growth", "0.01")

        run_btn = ttk.Button(sidebar, text="Run Simulation", command=self.run_simulation)
        run_btn.pack(pady=20, fill=tk.X)

        # Plot Area
        self.plot_frame = ttk.Frame(main_frame)
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, self.axs = plt.subplots(2, 2, figsize=(10, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def add_param(self, parent, label, key, default):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        ttk.Label(frame, text=label).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        entry = ttk.Entry(frame, textvariable=var, width=10)
        entry.pack(side=tk.RIGHT)
        self.params[key] = var

    def run_simulation(self):
        try:
            # Gather parameters
            pop = float(self.params['initial_pop'].get()) * 1e9
            years = int(self.params['years'].get())
            h_mid = float(self.params['h_midpoint'].get())
            h_growth = float(self.params['h_growth'].get())
            econ_sens = float(self.params['econ_sens'].get())
            tech_growth = float(self.params['tech_growth'].get())

            # Setup simulation
            config = EngineConfig(initial_population=pop, years=years)
            sim = SimulationManager(config)
            sim.add_driver('h_factor', LogisticDriver(midpoint=h_mid, growth_rate=h_growth))
            sim.add_driver('economy', EconomicDriver(decline_sensitivity=econ_sens))
            sim.add_driver('technology', TechnologyDriver(base_growth=tech_growth))

            # Run
            df = sim.run()

            # Update plots
            self.update_plots(df)

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def update_plots(self, df):
        for ax in self.axs.flat:
            ax.clear()

        # Population
        self.axs[0, 0].plot(df['year'], df['total_population'] / 1e9, color='blue')
        self.axs[0, 0].set_title("Total Population (Billions)")
        self.axs[0, 0].grid(True)

        # Economic Health
        self.axs[0, 1].plot(df['year'], df['economic_health'], color='orange')
        self.axs[0, 1].set_title("Economic Health Factor")
        self.axs[0, 1].grid(True)

        # H-Factor
        self.axs[1, 0].plot(df['year'], df['h_factor'], color='red')
        self.axs[1, 0].set_title("Cultural Shift (H-Factor)")
        self.axs[1, 0].grid(True)

        # Labor Force / Dependency
        self.axs[1, 1].plot(df['year'], df['labor_force'] / 1e9, label='Labor Force', color='green')
        self.axs[1, 1].set_title("Labor Force (Billions)")
        self.axs[1, 1].grid(True)

        self.fig.tight_layout()
        self.canvas.draw()

def main():
    root = tk.Tk()
    app = CEMGui(root)
    root.mainloop()

if __name__ == "__main__":
    main()
