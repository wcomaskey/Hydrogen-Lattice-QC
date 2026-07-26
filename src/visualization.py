"""
Visualization Module

Provides plotting utilities for analyzing VQE/QITE results:
- Energy convergence plots
- Error mitigation comparisons
- Circuit analysis visualizations
- Benchmark comparisons

All plots are designed for publication quality with consistent styling.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure
from matplotlib.axes import Axes

# Set publication-quality defaults
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (8, 6),
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Color scheme
COLORS = {
    'vqe': '#1f77b4',      # Blue
    'qite': '#ff7f0e',     # Orange
    'exact': '#2ca02c',    # Green
    'raw': '#d62728',      # Red
    'mitigated': '#9467bd', # Purple
    'jw': '#8c564b',       # Brown
    'bk': '#e377c2',       # Pink
}


def plot_convergence(
    energies: List[float],
    exact_energy: Optional[float] = None,
    title: str = "VQE Convergence",
    xlabel: str = "Iteration",
    ylabel: str = "Energy",
    ax: Optional[Axes] = None,
    show_error_band: bool = False,
    label: str = "VQE"
) -> Tuple[Figure, Axes]:
    """Plot energy convergence during optimization.
    
    Args:
        energies: List of energy values at each iteration
        exact_energy: Exact ground state energy for reference
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        ax: Existing axes to plot on
        show_error_band: Show error band around convergence
        label: Legend label
        
    Returns:
        Tuple of (Figure, Axes)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()
    
    iterations = range(1, len(energies) + 1)
    
    # Plot energy convergence
    ax.plot(iterations, energies, 'o-', color=COLORS['vqe'], 
            markersize=4, linewidth=1.5, label=label)
    
    # Add exact energy reference line
    if exact_energy is not None:
        ax.axhline(y=exact_energy, color=COLORS['exact'], 
                   linestyle='--', linewidth=2, label=f'Exact ({exact_energy:.4f})')
    
    # Error band (if multiple runs available)
    if show_error_band and len(energies) > 1:
        std = np.std(energies[-10:]) if len(energies) >= 10 else np.std(energies)
        final = energies[-1]
        ax.axhspan(final - std, final + std, alpha=0.2, color=COLORS['vqe'])
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc='upper right')
    
    # Add final energy annotation
    final_energy = energies[-1]
    ax.annotate(f'Final: {final_energy:.6f}', 
                xy=(len(energies), final_energy),
                xytext=(10, 10), textcoords='offset points',
                fontsize=9, color=COLORS['vqe'])
    
    plt.tight_layout()
    return fig, ax


def plot_vqe_vs_qite_convergence(
    vqe_energies: List[float],
    qite_energies: List[float],
    qite_times: Optional[List[float]] = None,
    exact_energy: Optional[float] = None,
    title: str = "VQE vs QITE Convergence"
) -> Tuple[Figure, Axes]:
    """Compare VQE and QITE convergence on same plot.
    
    Args:
        vqe_energies: VQE energy history
        qite_energies: QITE energy history
        qite_times: QITE imaginary time points
        exact_energy: Exact ground state energy
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: VQE convergence
    iterations = range(1, len(vqe_energies) + 1)
    ax1.plot(iterations, vqe_energies, 'o-', color=COLORS['vqe'],
             markersize=3, linewidth=1.5, label='VQE')
    
    if exact_energy is not None:
        ax1.axhline(y=exact_energy, color=COLORS['exact'],
                    linestyle='--', linewidth=2, label='Exact')
    
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Energy')
    ax1.set_title('VQE Convergence')
    ax1.legend()
    
    # Right: QITE convergence
    if qite_times is not None:
        x_qite = qite_times
        xlabel_qite = 'Imaginary Time τ'
    else:
        x_qite = range(1, len(qite_energies) + 1)
        xlabel_qite = 'Time Step'
    
    ax2.plot(x_qite, qite_energies, 's-', color=COLORS['qite'],
             markersize=3, linewidth=1.5, label='QITE')
    
    if exact_energy is not None:
        ax2.axhline(y=exact_energy, color=COLORS['exact'],
                    linestyle='--', linewidth=2, label='Exact')
    
    ax2.set_xlabel(xlabel_qite)
    ax2.set_ylabel('Energy')
    ax2.set_title('QITE Convergence')
    ax2.legend()
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_error_mitigation_comparison(
    raw_energy: float,
    mitigated_energies: Dict[str, float],
    exact_energy: float,
    title: str = "Error Mitigation Comparison"
) -> Tuple[Figure, Axes]:
    """Compare different error mitigation strategies.
    
    Args:
        raw_energy: Unmitigated energy
        mitigated_energies: Dict mapping strategy name to energy
        exact_energy: Exact ground state energy
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    strategies = ['Raw'] + list(mitigated_energies.keys())
    energies = [raw_energy] + list(mitigated_energies.values())
    errors = [abs(e - exact_energy) for e in energies]
    
    # Create bars
    x = np.arange(len(strategies))
    colors = [COLORS['raw']] + [COLORS['mitigated']] * len(mitigated_energies)
    
    bars = ax.bar(x, errors, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels
    for bar, error, energy in zip(bars, errors, energies):
        height = bar.get_height()
        ax.annotate(f'E={energy:.4f}\nΔE={error:.2e}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=45, ha='right')
    ax.set_ylabel('Absolute Error |E - E_exact|')
    ax.set_title(title)
    ax.set_yscale('log')
    
    # Add exact energy reference
    ax.axhline(y=0, color=COLORS['exact'], linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    return fig, ax


def plot_zne_extrapolation(
    noise_scales: List[float],
    energies: List[float],
    extrapolated_energy: float,
    exact_energy: Optional[float] = None,
    fit_type: str = 'quadratic',
    title: str = "Zero-Noise Extrapolation"
) -> Tuple[Figure, Axes]:
    """Plot ZNE extrapolation fit.
    
    Args:
        noise_scales: Noise scaling factors
        energies: Measured energies at each scale
        extrapolated_energy: Extrapolated zero-noise energy
        exact_energy: Exact energy for reference
        fit_type: Type of fit used
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Data points
    ax.scatter(noise_scales, energies, s=100, c=COLORS['raw'], 
               marker='o', label='Measured', zorder=5)
    
    # Fit curve
    x_fit = np.linspace(0, max(noise_scales) * 1.1, 100)
    
    if fit_type == 'linear':
        coeffs = np.polyfit(noise_scales, energies, 1)
        y_fit = np.polyval(coeffs, x_fit)
    elif fit_type == 'quadratic':
        coeffs = np.polyfit(noise_scales, energies, 2)
        y_fit = np.polyval(coeffs, x_fit)
    else:
        # Default to quadratic
        coeffs = np.polyfit(noise_scales, energies, 2)
        y_fit = np.polyval(coeffs, x_fit)
    
    ax.plot(x_fit, y_fit, '--', color=COLORS['mitigated'], 
            linewidth=2, label=f'{fit_type.capitalize()} fit')
    
    # Extrapolated point
    ax.scatter([0], [extrapolated_energy], s=150, c=COLORS['mitigated'],
               marker='*', label=f'Extrapolated ({extrapolated_energy:.4f})', zorder=6)
    
    # Exact energy
    if exact_energy is not None:
        ax.axhline(y=exact_energy, color=COLORS['exact'],
                   linestyle=':', linewidth=2, label=f'Exact ({exact_energy:.4f})')
    
    ax.set_xlabel('Noise Scale Factor')
    ax.set_ylabel('Energy')
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(-0.1, max(noise_scales) * 1.1)
    
    plt.tight_layout()
    return fig, ax


def plot_energy_landscape(
    param_values: np.ndarray,
    energies: np.ndarray,
    param_names: Optional[List[str]] = None,
    optimal_idx: Optional[int] = None,
    title: str = "Energy Landscape"
) -> Tuple[Figure, Axes]:
    """Plot 1D or 2D energy landscape.
    
    Args:
        param_values: Parameter values (1D or 2D array)
        energies: Corresponding energy values
        param_names: Names of parameters
        optimal_idx: Index of optimal point
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    if param_values.ndim == 1 or param_values.shape[1] == 1:
        # 1D landscape
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ax.plot(param_values.flatten(), energies, '-', 
                color=COLORS['vqe'], linewidth=2)
        
        if optimal_idx is not None:
            ax.scatter([param_values.flatten()[optimal_idx]], 
                      [energies[optimal_idx]],
                      s=100, c=COLORS['exact'], marker='*',
                      label='Optimal', zorder=5)
        
        xlabel = param_names[0] if param_names else 'Parameter'
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Energy')
        
    else:
        # 2D landscape (first two parameters)
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Reshape for contour plot
        n_points = int(np.sqrt(len(energies)))
        if n_points ** 2 == len(energies):
            X = param_values[:, 0].reshape(n_points, n_points)
            Y = param_values[:, 1].reshape(n_points, n_points)
            Z = energies.reshape(n_points, n_points)
            
            contour = ax.contourf(X, Y, Z, levels=20, cmap='viridis')
            plt.colorbar(contour, ax=ax, label='Energy')
            
            if optimal_idx is not None:
                ax.scatter([param_values[optimal_idx, 0]], 
                          [param_values[optimal_idx, 1]],
                          s=100, c='red', marker='*',
                          label='Optimal', zorder=5)
        else:
            # Scatter plot for irregular grids
            scatter = ax.scatter(param_values[:, 0], param_values[:, 1],
                               c=energies, cmap='viridis', s=50)
            plt.colorbar(scatter, ax=ax, label='Energy')
        
        xlabel = param_names[0] if param_names else 'Parameter 1'
        ylabel = param_names[1] if param_names and len(param_names) > 1 else 'Parameter 2'
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    
    ax.set_title(title)
    ax.legend()
    
    plt.tight_layout()
    return fig, ax


def plot_circuit_analysis(
    gate_counts: Dict[str, int],
    circuit_depth: int,
    estimated_fidelity: float,
    title: str = "Circuit Analysis"
) -> Tuple[Figure, Axes]:
    """Visualize circuit resource analysis.
    
    Args:
        gate_counts: Dictionary of gate type to count
        circuit_depth: Circuit depth
        estimated_fidelity: Estimated circuit fidelity
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Gate counts bar chart
    ax1 = axes[0]
    gates = list(gate_counts.keys())
    counts = list(gate_counts.values())
    
    colors = ['steelblue' if g not in ['cx', 'cz', 'swap'] else 'coral' for g in gates]
    ax1.barh(gates, counts, color=colors, edgecolor='black')
    ax1.set_xlabel('Count')
    ax1.set_title('Gate Counts')
    
    # Add legend for gate types
    patches = [
        mpatches.Patch(color='steelblue', label='1-qubit'),
        mpatches.Patch(color='coral', label='2-qubit')
    ]
    ax1.legend(handles=patches, loc='lower right')
    
    # Resource summary
    ax2 = axes[1]
    ax2.axis('off')
    
    total_1q = sum(c for g, c in gate_counts.items() 
                   if g not in ['cx', 'cz', 'swap', 'barrier'])
    total_2q = sum(c for g, c in gate_counts.items() 
                   if g in ['cx', 'cz', 'swap'])
    
    summary_text = f"""
    Circuit Summary
    ─────────────────
    Total Gates: {sum(counts)}
    1-Qubit Gates: {total_1q}
    2-Qubit Gates: {total_2q}
    Circuit Depth: {circuit_depth}
    
    Estimated Fidelity: {estimated_fidelity:.2%}
    """
    
    ax2.text(0.5, 0.5, summary_text, transform=ax2.transAxes,
             fontsize=12, verticalalignment='center',
             horizontalalignment='center',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    # Fidelity gauge
    ax3 = axes[2]
    
    # Create a simple gauge
    theta = np.linspace(0, np.pi, 100)
    r = 1
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    ax3.plot(x, y, 'k-', linewidth=3)
    ax3.set_xlim(-1.3, 1.3)
    ax3.set_ylim(-0.2, 1.3)
    ax3.set_aspect('equal')
    ax3.axis('off')
    
    # Needle position based on fidelity
    needle_angle = np.pi * (1 - estimated_fidelity)
    needle_x = 0.8 * np.cos(needle_angle)
    needle_y = 0.8 * np.sin(needle_angle)
    
    ax3.annotate('', xy=(needle_x, needle_y), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    
    # Labels
    ax3.text(-1.1, 0, '0%', fontsize=10, ha='center')
    ax3.text(1.1, 0, '100%', fontsize=10, ha='center')
    ax3.text(0, 1.15, f'Fidelity: {estimated_fidelity:.1%}', 
             fontsize=12, ha='center', fontweight='bold')
    ax3.set_title('Estimated Circuit Fidelity')
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_optimizer_comparison(
    results: Dict[str, List[Any]],
    exact_energy: float,
    title: str = "Optimizer Comparison"
) -> Tuple[Figure, Axes]:
    """Compare different optimizers.
    
    Args:
        results: Dict mapping optimizer name to list of results
        exact_energy: Exact ground state energy
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Final energies boxplot
    ax1 = axes[0]
    
    opt_names = list(results.keys())
    energy_data = []
    for name in opt_names:
        energies = [r.optimal_energy if hasattr(r, 'optimal_energy') 
                   else r.final_energy for r in results[name]]
        energy_data.append(energies)
    
    bp = ax1.boxplot(energy_data, tick_labels=opt_names, patch_artist=True)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(opt_names)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.axhline(y=exact_energy, color=COLORS['exact'], 
               linestyle='--', linewidth=2, label='Exact')
    ax1.set_ylabel('Final Energy')
    ax1.set_title('Energy Distribution by Optimizer')
    ax1.legend()
    
    # Right: Convergence time comparison
    ax2 = axes[1]
    
    time_data = []
    for name in opt_names:
        times = [r.total_time for r in results[name]]
        time_data.append(times)
    
    bp2 = ax2.boxplot(time_data, tick_labels=opt_names, patch_artist=True)
    
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('Computation Time (s)')
    ax2.set_title('Time Distribution by Optimizer')
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_transformation_comparison(
    jw_energies: List[float],
    bk_energies: List[float],
    exact_energy: float,
    title: str = "Jordan-Wigner vs Bravyi-Kitaev"
) -> Tuple[Figure, Axes]:
    """Compare Jordan-Wigner and Bravyi-Kitaev transformations.
    
    Args:
        jw_energies: Energies using Jordan-Wigner
        bk_energies: Energies using Bravyi-Kitaev
        exact_energy: Exact ground state energy
        title: Plot title
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Convergence comparison
    iterations = range(1, max(len(jw_energies), len(bk_energies)) + 1)
    
    ax.plot(range(1, len(jw_energies) + 1), jw_energies, 'o-',
            color=COLORS['jw'], markersize=4, linewidth=1.5, 
            label='Jordan-Wigner')
    
    ax.plot(range(1, len(bk_energies) + 1), bk_energies, 's-',
            color=COLORS['bk'], markersize=4, linewidth=1.5,
            label='Bravyi-Kitaev')
    
    ax.axhline(y=exact_energy, color=COLORS['exact'],
               linestyle='--', linewidth=2, label=f'Exact ({exact_energy:.4f})')
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Energy')
    ax.set_title(title)
    ax.legend()
    
    # Add error annotations
    jw_error = abs(jw_energies[-1] - exact_energy)
    bk_error = abs(bk_energies[-1] - exact_energy)
    
    ax.annotate(f'JW Error: {jw_error:.2e}', 
               xy=(0.02, 0.98), xycoords='axes fraction',
               fontsize=9, color=COLORS['jw'],
               verticalalignment='top')
    ax.annotate(f'BK Error: {bk_error:.2e}',
               xy=(0.02, 0.93), xycoords='axes fraction',
               fontsize=9, color=COLORS['bk'],
               verticalalignment='top')
    
    plt.tight_layout()
    return fig, ax


def create_summary_dashboard(
    vqe_result: Any,
    qite_result: Any,
    exact_energy: float,
    benchmark_results: Dict[str, Any]
) -> Figure:
    """Create a comprehensive summary dashboard.
    
    Args:
        vqe_result: VQE optimization result
        qite_result: QITE evolution result
        exact_energy: Exact ground state energy
        benchmark_results: Dictionary with benchmark statistics
        
    Returns:
        Figure with multi-panel dashboard
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Grid layout
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Top row: Convergence plots
    ax1 = fig.add_subplot(gs[0, 0])
    iterations = range(1, len(vqe_result.convergence_history) + 1)
    ax1.plot(iterations, vqe_result.convergence_history, 'o-',
             color=COLORS['vqe'], markersize=3)
    ax1.axhline(y=exact_energy, color=COLORS['exact'], linestyle='--')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Energy')
    ax1.set_title('VQE Convergence')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(qite_result.time_points, qite_result.energy_history, 's-',
             color=COLORS['qite'], markersize=3)
    ax2.axhline(y=exact_energy, color=COLORS['exact'], linestyle='--')
    ax2.set_xlabel('Imaginary Time τ')
    ax2.set_ylabel('Energy')
    ax2.set_title('QITE Convergence')
    
    # Top right: Summary metrics
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    
    vqe_error = abs(vqe_result.optimal_energy - exact_energy)
    qite_error = abs(qite_result.final_energy - exact_energy)
    
    summary = f"""
    SIMULATION RESULTS
    ══════════════════════
    
    Exact Energy: {exact_energy:.8f}
    
    VQE Results:
      Final Energy: {vqe_result.optimal_energy:.8f}
      Error: {vqe_error:.2e}
      Time: {vqe_result.total_time:.2f}s
      Iterations: {vqe_result.n_iterations}
    
    QITE Results:
      Final Energy: {qite_result.final_energy:.8f}
      Error: {qite_error:.2e}
      Time: {qite_result.total_time:.2f}s
      Converged: {qite_result.converged}
    """
    
    ax3.text(0.5, 0.5, summary, transform=ax3.transAxes,
             fontsize=10, verticalalignment='center',
             horizontalalignment='center',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Middle row: Error comparison
    ax4 = fig.add_subplot(gs[1, :2])
    
    methods = ['VQE', 'QITE']
    errors = [vqe_error, qite_error]
    colors = [COLORS['vqe'], COLORS['qite']]
    
    bars = ax4.bar(methods, errors, color=colors, alpha=0.8, edgecolor='black')
    ax4.set_ylabel('Absolute Error')
    ax4.set_title('Method Comparison')
    ax4.set_yscale('log')
    
    for bar, error in zip(bars, errors):
        height = bar.get_height()
        ax4.annotate(f'{error:.2e}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=10)
    
    # Middle right: Energy distribution
    ax5 = fig.add_subplot(gs[1, 2])
    
    if 'vqe_energies' in benchmark_results:
        data = [benchmark_results.get('vqe_energies', [vqe_result.optimal_energy]),
                benchmark_results.get('qite_energies', [qite_result.final_energy])]
    else:
        data = [[vqe_result.optimal_energy], [qite_result.final_energy]]
    
    bp = ax5.boxplot(data, tick_labels=['VQE', 'QITE'], patch_artist=True)
    bp['boxes'][0].set_facecolor(COLORS['vqe'])
    bp['boxes'][1].set_facecolor(COLORS['qite'])
    ax5.axhline(y=exact_energy, color=COLORS['exact'], linestyle='--')
    ax5.set_ylabel('Energy')
    ax5.set_title('Energy Distribution')
    
    # Bottom row: Additional analysis
    ax6 = fig.add_subplot(gs[2, 0])
    
    # Parameter evolution (if available)
    if hasattr(vqe_result, 'parameter_history') and vqe_result.parameter_history:
        param_history = np.array(vqe_result.parameter_history)
        for i in range(min(5, param_history.shape[1])):
            ax6.plot(param_history[:, i], alpha=0.7, label=f'θ_{i}')
        ax6.set_xlabel('Iteration')
        ax6.set_ylabel('Parameter Value')
        ax6.set_title('VQE Parameter Evolution')
        ax6.legend(fontsize=8)
    else:
        ax6.text(0.5, 0.5, 'Parameter history\nnot available',
                ha='center', va='center', transform=ax6.transAxes)
        ax6.set_title('VQE Parameter Evolution')
    
    ax7 = fig.add_subplot(gs[2, 1:])
    
    # Convergence rate comparison
    vqe_conv = np.array(vqe_result.convergence_history)
    qite_conv = np.array(qite_result.energy_history)
    
    # Normalize to show relative convergence
    vqe_rel = np.abs(vqe_conv - exact_energy) / np.abs(vqe_conv[0] - exact_energy + 1e-10)
    qite_rel = np.abs(qite_conv - exact_energy) / np.abs(qite_conv[0] - exact_energy + 1e-10)
    
    ax7.semilogy(range(len(vqe_rel)), vqe_rel, 'o-', 
                 color=COLORS['vqe'], markersize=3, label='VQE')
    ax7.semilogy(range(len(qite_rel)), qite_rel, 's-',
                 color=COLORS['qite'], markersize=3, label='QITE')
    ax7.set_xlabel('Step')
    ax7.set_ylabel('Relative Error')
    ax7.set_title('Convergence Rate Comparison')
    ax7.legend()
    
    fig.suptitle('Quantum Simulation Summary Dashboard', fontsize=16, y=0.98)
    
    return fig


def save_all_figures(
    figures: Dict[str, Figure],
    output_dir: str = './figures',
    format: str = 'png'
) -> None:
    """Save all figures to files.
    
    Args:
        figures: Dictionary mapping names to Figure objects
        output_dir: Output directory path
        format: Image format ('png', 'pdf', 'svg')
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    for name, fig in figures.items():
        filepath = os.path.join(output_dir, f'{name}.{format}')
        fig.savefig(filepath, format=format, dpi=300, bbox_inches='tight')
        print(f"Saved: {filepath}")
