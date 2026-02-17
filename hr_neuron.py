import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def hindmarsh_rose(t, state, a, b, c, d, r, s, X, I):
    """
    Hindmarsh-Rose neuron model equations.
    """
    x, y, z = state

    dxdt = y - a * x**3 + b * x**2 - z + I
    dydt = c - d * x**2 - y
    dzdt = r * (s * (x - X) - z)

    return [dxdt, dydt, dzdt]

def simulate(params, t_max=900.0, dt_max=0.02):
    """
    Simulates the Hindmarsh-Rose model using scipy.integrate.solve_ivp.
    """
    # Default parameters from the C++ code
    a = params.get('a', 1.0)
    b = params.get('b', 2.7)
    c = params.get('c', 1.0)
    d = params.get('d', 5.0)
    r = params.get('r', 0.01)
    s = params.get('s', 4.0)
    X = params.get('X', -1.3)
    I = params.get('I', 2.9)

    x0 = params.get('x', 0.0)
    y0 = params.get('y', 0.0)
    z0 = params.get('z', 0.0)

    initial_state = [x0, y0, z0]
    t_span = (0, t_max)

    # Using RK45 as in the original code (Runge-Kutta-Fehlberg 4-5)
    # The original code uses adaptive step size but also ensures steps are not too large (dt_max).
    # We use t_eval to enforce the output resolution.

    t_eval = np.arange(0, t_max, dt_max)

    sol = solve_ivp(
        fun=lambda t, y: hindmarsh_rose(t, y, a, b, c, d, r, s, X, I),
        t_span=t_span,
        y0=initial_state,
        method='RK45',
        t_eval=t_eval,
        max_step=dt_max
    )

    return sol

def plot_results(sol, filename_ts='hr_simulation.png', filename_ps='hr_phase_space.png'):
    """
    Plots the simulation results and saves them to files, mimicking the original visual style.
    """
    t = sol.t
    x = sol.y[0]
    y = sol.y[1]
    z = sol.y[2]

    # Colors from original C++ code (HRPlot.hh)
    color_x = (0.5, 0.2, 1.0)
    color_y = (0.8, 0.2, 0.4)
    color_z = (0.6, 0.9, 0.3)
    color_ps = (0.9, 0.6, 0.3)

    # Common style settings
    bg_color = 'black'
    fg_color = 'white'

    # --- Time Series Plot ---
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    ax.plot(t, x, label='x(t) (membrane potential)', color=color_x, linewidth=1)
    ax.plot(t, y, label='y(t) (fast channels)', color=color_y, linewidth=1)
    ax.plot(t, z, label='z(t) (slow channels)', color=color_z, linewidth=1)

    # Styling axes
    ax.spines['bottom'].set_color(fg_color)
    ax.spines['top'].set_color(fg_color)
    ax.spines['right'].set_color(fg_color)
    ax.spines['left'].set_color(fg_color)
    ax.tick_params(axis='x', colors=fg_color)
    ax.tick_params(axis='y', colors=fg_color)
    ax.yaxis.label.set_color(fg_color)
    ax.xaxis.label.set_color(fg_color)
    ax.title.set_color(fg_color)

    ax.set_xlabel('Time')
    ax.set_ylabel('Amplitude')
    ax.set_title('Hindmarsh-Rose Neuron Model - Time Series')

    # Legend
    legend = ax.legend()
    frame = legend.get_frame()
    frame.set_facecolor(bg_color)
    frame.set_edgecolor(fg_color)
    for text in legend.get_texts():
        text.set_color(fg_color)

    plt.tight_layout()
    plt.savefig(filename_ts)
    plt.close()

    # --- Phase Space Plot (y vs x) ---
    fig_ps, ax_ps = plt.subplots(figsize=(8, 8))
    fig_ps.patch.set_facecolor(bg_color)
    ax_ps.set_facecolor(bg_color)

    ax_ps.plot(x, y, color=color_ps, linewidth=1)

    # Styling axes
    ax_ps.spines['bottom'].set_color(fg_color)
    ax_ps.spines['top'].set_color(fg_color)
    ax_ps.spines['right'].set_color(fg_color)
    ax_ps.spines['left'].set_color(fg_color)
    ax_ps.tick_params(axis='x', colors=fg_color)
    ax_ps.tick_params(axis='y', colors=fg_color)
    ax_ps.yaxis.label.set_color(fg_color)
    ax_ps.xaxis.label.set_color(fg_color)
    ax_ps.title.set_color(fg_color)

    ax_ps.set_xlabel('x (Membrane Potential)')
    ax_ps.set_ylabel('y (Fast Channels)')
    ax_ps.set_title('Hindmarsh-Rose Neuron Model - Phase Space (X-Y)')

    plt.tight_layout()
    plt.savefig(filename_ps)
    plt.close()

if __name__ == "__main__":
    # Default parameters from main.cc
    params = {
        'a': 1.0,
        'b': 2.7,
        'c': 1.0,
        'd': 5.0,
        'r': 0.01,
        's': 4.0,
        'X': -1.3,
        'I': 2.9,
        'x': 0.0,
        'y': 0.0,
        'z': 0.0,
    }

    # Default time from main.cc (t label: 20.0 to 9e3, default 9e2 = 900)
    t_max = 900.0

    print("Running Hindmarsh-Rose simulation with default parameters...")
    # dt_max=0.02 ensures high quality for phase space plot
    sol = simulate(params, t_max=t_max, dt_max=0.02)

    if sol.success:
        print("Simulation successful.")
        print(f"Time points computed: {len(sol.t)}")
        plot_results(sol)
        print("Plots saved to 'hr_simulation.png' and 'hr_phase_space.png'.")
    else:
        print("Simulation failed.")
        print(sol.message)
