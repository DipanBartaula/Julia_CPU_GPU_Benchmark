import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress


# Try optional sklearn imports (visualization falls back if not available)
try:
    from sklearn.preprocessing import StandardScaler
except Exception:
    StandardScaler = None

import types
import run_benchmarks as rb


def visualize_results(self, df):
        """Create comprehensive visualizations with smooth interpolation"""
        
        # Separate Standard and Exceptions categories
        df_standard = df[df['category'] == 'Standard'].copy()
        df_exceptions = df[df['category'] == 'Exceptions'].copy()
        
        # Create figure with subplots
        fig = plt.figure(figsize=(18, 14))
        
        # 1. Combined Bar Chart showing both categories
        ax1 = plt.subplot(3, 2, 1)
        x = np.arange(len(df))
        width = 0.35
        
        # Color bars based on winner
        cpu_colors = ['#FF6B6B' if w == 'GPU' else '#90EE90' for w in df['winner']]
        gpu_colors = ['#4ECDC4' if w == 'GPU' else '#FFB6C1' for w in df['winner']]
        
        bars1 = ax1.bar(x - width/2, df['cpu_time'], width, label='CPU', 
                       color=cpu_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax1.bar(x + width/2, df['gpu_time'], width, label='GPU', 
                       color=gpu_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax1.set_xlabel('Simulation', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
        ax1.set_title('CPU vs GPU Execution Time (All Simulations)', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(df['description'], rotation=90, ha='right', fontsize=8)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_yscale('log')  # Log scale for better visibility
        
        # Add winner labels
        for i, (idx, row) in enumerate(df.iterrows()):
            y_pos = max(row['cpu_time'], row['gpu_time']) * 1.1
            ax1.text(i, y_pos, f"{row['winner']}", ha='center', va='bottom', 
                    fontsize=7, fontweight='bold', 
                    color='green' if row['winner'] == 'GPU' else 'red')
        
        # 2. Speedup Factor with color coding
        ax2 = plt.subplot(3, 2, 2)
        
        # Sort by speedup
        df_sorted = df.sort_values('speedup', ascending=True)
        
        # Color based on winner
        colors = ['#90EE90' if s < 1 else '#4ECDC4' for s in df_sorted['speedup']]
        
        bars = ax2.barh(range(len(df_sorted)), df_sorted['speedup'], 
                       color=colors, alpha=0.85, edgecolor='black', linewidth=1)
        ax2.set_yticks(range(len(df_sorted)))
        ax2.set_yticklabels(df_sorted['description'], fontsize=9)
        ax2.set_xlabel('Speedup Factor (CPU/GPU)', fontsize=12, fontweight='bold')
        ax2.set_title('Performance Comparison (Sorted by Speedup)', fontsize=14, fontweight='bold')
        ax2.axvline(x=1, color='red', linestyle='--', linewidth=2, label='Break-even', alpha=0.7)
        
        # Add annotations
        for i, (idx, row) in enumerate(df_sorted.iterrows()):
            speedup = row['speedup']
            label = f"{speedup:.2f}x"
            x_pos = speedup + 0.1 if speedup > 1 else speedup - 0.1
            ha = 'left' if speedup > 1 else 'right'
            ax2.text(x_pos, i, label, ha=ha, va='center', fontsize=9, fontweight='bold')
        
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)
        
        # 3. SMOOTH comparison for Standard simulations
        if len(df_standard) > 0:
            ax3 = plt.subplot(3, 2, 3)
            
            x_original = np.arange(len(df_standard))
            
            if len(df_standard) > 2:  # Need at least 3 points for cubic spline
                x_smooth = np.linspace(0, len(df_standard) - 1, 300)
                
                try:
                    cpu_spline = CubicSpline(x_original, df_standard['cpu_time'].values)
                    cpu_smooth = cpu_spline(x_smooth)
                    cpu_smooth = gaussian_filter1d(cpu_smooth, sigma=2)
                    
                    gpu_spline = CubicSpline(x_original, df_standard['gpu_time'].values)
                    gpu_smooth = gpu_spline(x_smooth)
                    gpu_smooth = gaussian_filter1d(gpu_smooth, sigma=2)
                    
                    ax3.plot(x_smooth, cpu_smooth, '-', label='CPU (Smooth)', 
                            color='#FF6B6B', linewidth=3, alpha=0.8)
                    ax3.plot(x_smooth, gpu_smooth, '-', label='GPU (Smooth)', 
                            color='#4ECDC4', linewidth=3, alpha=0.8)
                    
                    ax3.fill_between(x_smooth, cpu_smooth, alpha=0.1, color='#FF6B6B')
                    ax3.fill_between(x_smooth, gpu_smooth, alpha=0.1, color='#4ECDC4')
                except:
                    pass
            
            # Always plot original points
            ax3.scatter(x_original, df_standard['cpu_time'], s=100, c='#CC0000', 
                      edgecolors='white', linewidth=2, zorder=5, marker='o', label='CPU (Actual)')
            ax3.scatter(x_original, df_standard['gpu_time'], s=100, c='#008B8B', 
                      edgecolors='white', linewidth=2, zorder=5, marker='s', label='GPU (Actual)')
            
            ax3.set_yscale('log')
            ax3.set_xlabel('Standard Simulation Index', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Time (log scale)', fontsize=11, fontweight='bold')
            ax3.set_title('Standard Simulations (Smooth)', fontsize=13, fontweight='bold')
            ax3.legend(fontsize=8)
            ax3.grid(True, alpha=0.3, which='both')
            ax3.set_xticks(x_original)
            ax3.set_xticklabels(range(1, len(df_standard)+1))
        
        # 4. SMOOTH comparison for Exceptions simulations
        if len(df_exceptions) > 0:
            ax4 = plt.subplot(3, 2, 4)
            
            x_original = np.arange(len(df_exceptions))
            
            if len(df_exceptions) > 2:  # Need at least 3 points for cubic spline
                x_smooth = np.linspace(0, len(df_exceptions) - 1, 300)
                
                try:
                    cpu_spline = CubicSpline(x_original, df_exceptions['cpu_time'].values)
                    cpu_smooth = cpu_spline(x_smooth)
                    cpu_smooth = gaussian_filter1d(cpu_smooth, sigma=2)
                    
                    gpu_spline = CubicSpline(x_original, df_exceptions['gpu_time'].values)
                    gpu_smooth = gpu_spline(x_smooth)
                    gpu_smooth = gaussian_filter1d(gpu_smooth, sigma=2)
                    
                    ax4.plot(x_smooth, cpu_smooth, '-', label='CPU (Smooth)', 
                            color='#90EE90', linewidth=3, alpha=0.8)
                    ax4.plot(x_smooth, gpu_smooth, '-', label='GPU (Smooth)', 
                            color='#FFB6C1', linewidth=3, alpha=0.8)
                    
                    ax4.fill_between(x_smooth, cpu_smooth, alpha=0.1, color='#90EE90')
                    ax4.fill_between(x_smooth, gpu_smooth, alpha=0.1, color='#FFB6C1')
                except:
                    pass
            
            # Always plot original points
            ax4.scatter(x_original, df_exceptions['cpu_time'], s=100, c='#006400', 
                      edgecolors='white', linewidth=2, zorder=5, marker='o', label='CPU (Actual)')
            ax4.scatter(x_original, df_exceptions['gpu_time'], s=100, c='#8B0000', 
                      edgecolors='white', linewidth=2, zorder=5, marker='s', label='GPU (Actual)')
            
            ax4.set_yscale('log')
            ax4.set_xlabel('Exceptions Simulation Index', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Time (log scale)', fontsize=11, fontweight='bold')
            ax4.set_title('Exception Cases (Smooth)', fontsize=13, fontweight='bold')
            ax4.legend(fontsize=8)
            ax4.grid(True, alpha=0.3, which='both')
            ax4.set_xticks(x_original)
            ax4.set_xticklabels(range(1, len(df_exceptions)+1))
        
        # 5. Category Distribution Pie Chart
        ax5 = plt.subplot(3, 2, 5)
        
        gpu_wins = len(df[df['winner'] == 'GPU'])
        cpu_wins = len(df[df['winner'] == 'CPU'])
        
        sizes = [gpu_wins, cpu_wins]
        colors_pie = ['#4ECDC4', '#FF6B6B']
        explode = (0.1, 0.1)
        
        wedges, texts, autotexts = ax5.pie(sizes, explode=explode, labels=['GPU Wins', 'CPU Wins'],
                                            colors=colors_pie, autopct='%1.1f%%',
                                            shadow=True, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        ax5.set_title('Winner Distribution', fontsize=14, fontweight='bold')
        
        # 6. Statistics Summary
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis('off')
        
        standard_avg = df_standard['speedup'].mean() if len(df_standard) > 0 else 0
        exceptions_avg = df_exceptions['speedup'].mean() if len(df_exceptions) > 0 else 0
        
        stats_text = f"""
        COMPREHENSIVE STATISTICS
        {'=' * 45}
        
        Total Simulations:        {len(df)}
        GPU Wins:                 {gpu_wins} ({gpu_wins/len(df)*100:.1f}%)
        CPU Wins:                 {cpu_wins} ({cpu_wins/len(df)*100:.1f}%)
        
        STANDARD SIMULATIONS:
        ----------------------
        Count:                    {len(df_standard)}
        Avg Speedup:              {standard_avg:.2f}x
        Max Speedup:              {df_standard['speedup'].max():.2f}x
        ({df_standard.loc[df_standard['speedup'].idxmax(), 'description'] if len(df_standard) > 0 else 'N/A'})
        
        EXCEPTION CASES:
        ----------------------
        Count:                    {len(df_exceptions)}
        Avg Speedup:              {exceptions_avg:.2f}x
        Min Speedup:              {df_exceptions['speedup'].min():.2f}x
        ({df_exceptions.loc[df_exceptions['speedup'].idxmin(), 'description'] if len(df_exceptions) > 0 else 'N/A'})
        
        OVERALL TIMING:
        ----------------------
        Total CPU Time:           {df['cpu_time'].sum():.2f}s
        Total GPU Time:           {df['gpu_time'].sum():.2f}s
        Net Time Difference:      {df['cpu_time'].sum() - df['gpu_time'].sum():.2f}s
        """
        
        ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
                fontsize=9.5, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/benchmark_comparison.png", dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved to {self.output_dir}/benchmark_comparison.png")
        
        # Additional detailed plot
        self.create_detailed_plots(df)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(18, 14))
        
        # 1. Combined Bar Chart showing both categories
        ax1 = plt.subplot(3, 2, 1)
        x = np.arange(len(df))
        width = 0.35
        
        # Color bars based on winner
        cpu_colors = ['#FF6B6B' if w == 'GPU' else '#90EE90' for w in df['winner']]
        gpu_colors = ['#4ECDC4' if w == 'GPU' else '#FFB6C1' for w in df['winner']]
        
        bars1 = ax1.bar(x - width/2, df['cpu_time'], width, label='CPU', 
                       color=cpu_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax1.bar(x + width/2, df['gpu_time'], width, label='GPU', 
                       color=gpu_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax1.set_xlabel('Simulation', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
        ax1.set_title('CPU vs GPU Execution Time (All Simulations)', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(df['description'], rotation=90, ha='right', fontsize=8)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_yscale('log')  # Log scale for better visibility
        
        # Add winner labels
        for i, (idx, row) in enumerate(df.iterrows()):
            y_pos = max(row['cpu_time'], row['gpu_time']) * 1.1
            ax1.text(i, y_pos, f"{row['winner']}", ha='center', va='bottom', 
                    fontsize=7, fontweight='bold', 
                    color='green' if row['winner'] == 'GPU' else 'red')
        
        # 2. Speedup Factor with color coding
        ax2 = plt.subplot(3, 2, 2)
        
        # Sort by speedup
        df_sorted = df.sort_values('speedup', ascending=True)
        
        # Color based on winner
        colors = ['#90EE90' if s > 1 else '#FFB6C1' for s in df_sorted['speedup']]
        
        bars = ax2.barh(range(len(df_sorted)), df_sorted['speedup'], 
                       color=colors, alpha=0.85, edgecolor='black', linewidth=1)
        ax2.set_yticks(range(len(df_sorted)))
        ax2.set_yticklabels(df_sorted['description'], fontsize=9)
        ax2.set_xlabel('Speedup Factor (CPU/GPU)', fontsize=12, fontweight='bold')
        ax2.set_title('Performance Comparison (Sorted by Speedup)', fontsize=14, fontweight='bold')
        ax2.axvline(x=1, color='red', linestyle='--', linewidth=2, label='Break-even', alpha=0.7)
        
        # Add annotations
        for i, (idx, row) in enumerate(df_sorted.iterrows()):
            speedup = row['speedup']
            label = f"{speedup:.2f}x"
            x_pos = speedup + 0.1 if speedup > 1 else speedup - 0.1
            ha = 'left' if speedup > 1 else 'right'
            ax2.text(x_pos, i, label, ha=ha, va='center', fontsize=9, fontweight='bold')
        
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)
        
        # 3. SMOOTH comparison for GPU-faster simulations
        if len(df_gpu_faster) > 0:
            ax3 = plt.subplot(3, 2, 3)
            
            x_original = np.arange(len(df_gpu_faster))
            x_smooth = np.linspace(0, len(df_gpu_faster) - 1, 300)
            
            try:
                cpu_spline = CubicSpline(x_original, df_gpu_faster['cpu_time'].values)
                cpu_smooth = cpu_spline(x_smooth)
                cpu_smooth = gaussian_filter1d(cpu_smooth, sigma=2)
                
                gpu_spline = CubicSpline(x_original, df_gpu_faster['gpu_time'].values)
                gpu_smooth = gpu_spline(x_smooth)
                gpu_smooth = gaussian_filter1d(gpu_smooth, sigma=2)
                
                ax3.plot(x_smooth, cpu_smooth, '-', label='CPU (Smooth)', 
                        color='#FF6B6B', linewidth=3, alpha=0.8)
                ax3.plot(x_smooth, gpu_smooth, '-', label='GPU (Smooth)', 
                        color='#4ECDC4', linewidth=3, alpha=0.8)
                
                ax3.scatter(x_original, df_gpu_faster['cpu_time'], s=100, c='#CC0000', 
                          edgecolors='white', linewidth=2, zorder=5, marker='o', label='CPU (Actual)')
                ax3.scatter(x_original, df_gpu_faster['gpu_time'], s=100, c='#008B8B', 
                          edgecolors='white', linewidth=2, zorder=5, marker='s', label='GPU (Actual)')
                
                ax3.fill_between(x_smooth, cpu_smooth, alpha=0.1, color='#FF6B6B')
                ax3.fill_between(x_smooth, gpu_smooth, alpha=0.1, color='#4ECDC4')
            except:
                ax3.plot(x_original, df_gpu_faster['cpu_time'], 'o-', linewidth=2)
                ax3.plot(x_original, df_gpu_faster['gpu_time'], 's-', linewidth=2)
            
            ax3.set_yscale('log')
            ax3.set_xlabel('GPU-Faster Simulation Index', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Time (log scale)', fontsize=11, fontweight='bold')
            ax3.set_title('GPU Outperforms CPU (Smooth)', fontsize=13, fontweight='bold')
            ax3.legend(fontsize=8)
            ax3.grid(True, alpha=0.3, which='both')
            ax3.set_xticks(x_original)
            ax3.set_xticklabels(range(1, len(df_gpu_faster)+1))
        
        # 4. SMOOTH comparison for CPU-faster simulations
        if len(df_cpu_faster) > 0:
            ax4 = plt.subplot(3, 2, 4)
            
            x_original = np.arange(len(df_cpu_faster))
            x_smooth = np.linspace(0, len(df_cpu_faster) - 1, 300)
            
            try:
                cpu_spline = CubicSpline(x_original, df_cpu_faster['cpu_time'].values)
                cpu_smooth = cpu_spline(x_smooth)
                cpu_smooth = gaussian_filter1d(cpu_smooth, sigma=2)
                
                gpu_spline = CubicSpline(x_original, df_cpu_faster['gpu_time'].values)
                gpu_smooth = gpu_spline(x_smooth)
                gpu_smooth = gaussian_filter1d(gpu_smooth, sigma=2)
                
                ax4.plot(x_smooth, cpu_smooth, '-', label='CPU (Smooth)', 
                        color='#90EE90', linewidth=3, alpha=0.8)
                ax4.plot(x_smooth, gpu_smooth, '-', label='GPU (Smooth)', 
                        color='#FFB6C1', linewidth=3, alpha=0.8)
                
                ax4.scatter(x_original, df_cpu_faster['cpu_time'], s=100, c='#006400', 
                          edgecolors='white', linewidth=2, zorder=5, marker='o', label='CPU (Actual)')
                ax4.scatter(x_original, df_cpu_faster['gpu_time'], s=100, c='#8B0000', 
                          edgecolors='white', linewidth=2, zorder=5, marker='s', label='GPU (Actual)')
                
                ax4.fill_between(x_smooth, cpu_smooth, alpha=0.1, color='#90EE90')
                ax4.fill_between(x_smooth, gpu_smooth, alpha=0.1, color='#FFB6C1')
            except:
                ax4.plot(x_original, df_cpu_faster['cpu_time'], 'o-', linewidth=2)
                ax4.plot(x_original, df_cpu_faster['gpu_time'], 's-', linewidth=2)
            
            ax4.set_yscale('log')
            ax4.set_xlabel('CPU-Faster Simulation Index', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Time (log scale)', fontsize=11, fontweight='bold')
            ax4.set_title('CPU Outperforms GPU (Smooth)', fontsize=13, fontweight='bold')
            ax4.legend(fontsize=8)
            ax4.grid(True, alpha=0.3, which='both')
            ax4.set_xticks(x_original)
            ax4.set_xticklabels(range(1, len(df_cpu_faster)+1))
        
        # 5. Category Distribution Pie Chart
        ax5 = plt.subplot(3, 2, 5)
        
        gpu_wins = len(df[df['winner'] == 'GPU'])
        cpu_wins = len(df[df['winner'] == 'CPU'])
        
        sizes = [gpu_wins, cpu_wins]
        colors_pie = ['#4ECDC4', '#FF6B6B']
        explode = (0.1, 0.1)
        
        wedges, texts, autotexts = ax5.pie(sizes, explode=explode, labels=['GPU Wins', 'CPU Wins'],
                                            colors=colors_pie, autopct='%1.1f%%',
                                            shadow=True, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        ax5.set_title('Winner Distribution', fontsize=14, fontweight='bold')
        
        # 6. Statistics Summary
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis('off')
        
        gpu_faster_avg = df_gpu_faster['speedup'].mean() if len(df_gpu_faster) > 0 else 0
        cpu_faster_avg = df_cpu_faster['speedup'].mean() if len(df_cpu_faster) > 0 else 0
        
        stats_text = f"""
        COMPREHENSIVE STATISTICS
        {'=' * 45}
        
        Total Simulations:        {len(df)}
        GPU Wins:                 {gpu_wins} ({gpu_wins/len(df)*100:.1f}%)
        CPU Wins:                 {cpu_wins} ({cpu_wins/len(df)*100:.1f}%)
        
        GPU-FASTER SIMULATIONS:
        ----------------------
        Count:                    {len(df_gpu_faster)}
        Avg Speedup:              {gpu_faster_avg:.2f}x
        Max Speedup:              {df_gpu_faster['speedup'].max():.2f}x
        ({df_gpu_faster.loc[df_gpu_faster['speedup'].idxmax(), 'description'] if len(df_gpu_faster) > 0 else 'N/A'})
        
        CPU-FASTER SIMULATIONS:
        ----------------------
        Count:                    {len(df_cpu_faster)}
        Avg "Slowdown":           {1/cpu_faster_avg:.2f}x
        Best CPU Performance:     {df_cpu_faster['speedup'].min():.2f}x
        ({df_cpu_faster.loc[df_cpu_faster['speedup'].idxmin(), 'description'] if len(df_cpu_faster) > 0 else 'N/A'})
        
        OVERALL TIMING:
        ----------------------
        Total CPU Time:           {df['cpu_time'].sum():.2f}s
        Total GPU Time:           {df['gpu_time'].sum():.2f}s
        Net Time Difference:      {df['cpu_time'].sum() - df['gpu_time'].sum():.2f}s
        """
        
        ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
                fontsize=9.5, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/benchmark_comparison.png", dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved to {self.output_dir}/benchmark_comparison.png")
        
        # Additional detailed plot
        self.create_detailed_plots(df)
        
        plt.show()
    
def create_detailed_plots(self, df):
        """Create additional detailed visualization plots with smooth interpolation"""
        
        # Separate categories
        df_standard = df[df['category'] == 'Standard'].copy()
        df_exceptions = df[df['category'] == 'Exceptions'].copy()
        
        # === PLOT 1: Category Comparison Chart ===
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Standard simulations
        if len(df_standard) > 0:
            x = np.arange(len(df_standard))
            width = 0.35
            
            axes[0].bar(x - width/2, df_standard['cpu_time'], width, 
                       label='CPU', color='#FF6B6B', alpha=0.8, edgecolor='black')
            axes[0].bar(x + width/2, df_standard['gpu_time'], width, 
                       label='GPU', color='#4ECDC4', alpha=0.8, edgecolor='black')
            
            axes[0].set_xlabel('Simulation', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('Execution Time (s)', fontsize=12, fontweight='bold')
            axes[0].set_title('Standard Simulations', fontsize=14, fontweight='bold', color='blue')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(df_standard['description'], rotation=45, ha='right', fontsize=9)
            axes[0].legend()
            axes[0].grid(axis='y', alpha=0.3)
            axes[0].set_yscale('log')
        
        # Exceptions simulations
        if len(df_exceptions) > 0:
            x = np.arange(len(df_exceptions))
            width = 0.35
            
            axes[1].bar(x - width/2, df_exceptions['cpu_time'], width, 
                       label='CPU', color='#90EE90', alpha=0.8, edgecolor='black')
            axes[1].bar(x + width/2, df_exceptions['gpu_time'], width, 
                       label='GPU', color='#FFB6C1', alpha=0.8, edgecolor='black')
            
            axes[1].set_xlabel('Simulation', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Execution Time (s)', fontsize=12, fontweight='bold')
            axes[1].set_title('Exception Cases', fontsize=14, fontweight='bold', color='orange')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(df_exceptions['description'], rotation=45, ha='right', fontsize=9)
            axes[1].legend()
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/category_comparison.png", dpi=300, bbox_inches='tight')
        print(f"✓ Category comparison saved to {self.output_dir}/category_comparison.png")
        plt.close()
        
        # === PLOT 2: Smooth Speedup Curves by Category ===
        fig, ax = plt.subplots(figsize=(14, 7))
        
        x_original = np.arange(len(df))
        
        if len(df) > 2:
            x_smooth = np.linspace(0, len(df) - 1, 500)
            
            try:
                speedup_spline = CubicSpline(x_original, df['speedup'])
                speedup_smooth = speedup_spline(x_smooth)
                speedup_smooth = gaussian_filter1d(speedup_smooth, sigma=1.5)
                
                # Plot smooth curve
                ax.plot(x_smooth, speedup_smooth, '-', color='#2E86DE', 
                       linewidth=4, alpha=0.9, label='Interpolated Speedup')
                
                # Fill regions
                ax.fill_between(x_smooth, 1, speedup_smooth, where=(speedup_smooth > 1), 
                               alpha=0.3, color='green', label='GPU Wins')
                ax.fill_between(x_smooth, speedup_smooth, 1, where=(speedup_smooth < 1), 
                               alpha=0.3, color='red', label='CPU Wins')
                
            except Exception as e:
                print(f"Speedup interpolation warning: {e}")
        
        # Plot actual points with colors based on winner
        colors = ['#90EE90' if w == 'CPU' else '#4ECDC4' for w in df['winner']]
        ax.scatter(x_original, df['speedup'], s=200, c=colors, 
                  edgecolors='black', linewidth=2, zorder=5, alpha=0.9)
        
        # Reference line
        ax.axhline(y=1, color='black', linestyle='-', linewidth=2, alpha=0.7, label='Break-even')
        
        ax.set_xlabel('Simulation Index', fontsize=14, fontweight='bold')
        ax.set_ylabel('Speedup Factor (CPU/GPU)', fontsize=14, fontweight='bold')
        ax.set_title('Smooth Speedup Progression Across All Simulations', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=11, loc='best')
        ax.set_xticks(x_original)
        ax.set_xticklabels(range(1, len(df)+1))
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/smooth_speedup_all.png", dpi=300, bbox_inches='tight')
        print(f"✓ Smooth speedup curve saved to {self.output_dir}/smooth_speedup_all.png")
        plt.close()
        
        # === PLOT 3: Performance Ratio Heatmap ===
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create a matrix for heatmap
        metrics = ['CPU Time', 'GPU Time', 'Speedup', 'Winner Score']
        data_matrix = []
        
        for _, row in df.iterrows():
            winner_score = 1.0 if row['winner'] == 'GPU' else -1.0
            data_matrix.append([row['cpu_time'], row['gpu_time'], row['speedup'], winner_score])
        
        data_matrix = np.array(data_matrix).T
        
        # Normalize each row for better visualization
        try:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            data_normalized = scaler.fit_transform(data_matrix)
        except:
            # Fallback normalization
            data_normalized = (data_matrix - data_matrix.mean(axis=1, keepdims=True)) / (data_matrix.std(axis=1, keepdims=True) + 1e-8)
        
        im = ax.imshow(data_normalized, cmap='RdYlGn', aspect='auto', interpolation='bilinear')
        
        # Set ticks
        ax.set_xticks(np.arange(len(df)))
        ax.set_yticks(np.arange(len(metrics)))
        ax.set_xticklabels(df['description'], rotation=90, ha='right', fontsize=9)
        ax.set_yticklabels(metrics, fontsize=11)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Normalized Value', fontsize=11, fontweight='bold')
        
        ax.set_title('Performance Metrics Heatmap (Normalized)', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/performance_heatmap.png", dpi=300, bbox_inches='tight')
        print(f"✓ Performance heatmap saved to {self.output_dir}/performance_heatmap.png")
        plt.close()
        
        # === PLOT 4: Detailed Results Table ===
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = []
        for _, row in df.iterrows():
            improvement = ((row['cpu_time'] - row['gpu_time']) / row['cpu_time'] * 100)
            table_data.append([
                row['description'],
                row['category'],
                f"{row['cpu_time']:.4f}s",
                f"{row['gpu_time']:.4f}s",
                f"{row['speedup']:.2f}x",
                row['winner'],
                f"{improvement:.1f}%"
            ])
        
        table = ax.table(cellText=table_data,
                        colLabels=['Simulation', 'Category', 'CPU Time', 'GPU Time', 'Speedup', 'Winner', 'Improvement'],
                        cellLoc='left',
                        loc='center',
                        colWidths=[0.25, 0.12, 0.12, 0.12, 0.12, 0.10, 0.12])
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.8)
        
        # Color code based on winner
        for i in range(len(table_data)):
            winner = df.iloc[i]['winner']
            if winner == 'GPU':
                table[(i+1, 5)].set_facecolor('#90EE90')
            else:
                table[(i+1, 5)].set_facecolor('#FFB6C1')
            
            # Color code speedup
            speedup = df.iloc[i]['speedup']
            if speedup > 5:
                color = '#006400'  # Dark green
            elif speedup > 1:
                color = '#90EE90'  # Light green
            elif speedup > 0.5:
                color = '#FFFFE0'  # Light yellow
            else:
                color = '#FFB6C1'  # Light red
            table[(i+1, 4)].set_facecolor(color)
        
        # Style header
        for i in range(7):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Comprehensive Benchmark Results Table', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(f"{self.output_dir}/results_table.png", dpi=300, bbox_inches='tight')
        print(f"✓ Results table saved to {self.output_dir}/results_table.png")
        plt.close()
        
        plt.show()
        
        # === PLOT 1: Category Comparison Chart ===
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # GPU-Faster simulations
        if len(df_gpu_faster) > 0:
            x = np.arange(len(df_gpu_faster))
            width = 0.35
            
            axes[0].bar(x - width/2, df_gpu_faster['cpu_time'], width, 
                       label='CPU', color='#FF6B6B', alpha=0.8, edgecolor='black')
            axes[0].bar(x + width/2, df_gpu_faster['gpu_time'], width, 
                       label='GPU', color='#4ECDC4', alpha=0.8, edgecolor='black')
            
            axes[0].set_xlabel('Simulation', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('Execution Time (s)', fontsize=12, fontweight='bold')
            axes[0].set_title('GPU Outperforms CPU', fontsize=14, fontweight='bold', color='green')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(df_gpu_faster['description'], rotation=45, ha='right', fontsize=9)
            axes[0].legend()
            axes[0].grid(axis='y', alpha=0.3)
            axes[0].set_yscale('log')
        
        # CPU-Faster simulations
        if len(df_cpu_faster) > 0:
            x = np.arange(len(df_cpu_faster))
            width = 0.35
            
            axes[1].bar(x - width/2, df_cpu_faster['cpu_time'], width, 
                       label='CPU', color='#90EE90', alpha=0.8, edgecolor='black')
            axes[1].bar(x + width/2, df_cpu_faster['gpu_time'], width, 
                       label='GPU', color='#FFB6C1', alpha=0.8, edgecolor='black')
            
            axes[1].set_xlabel('Simulation', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Execution Time (s)', fontsize=12, fontweight='bold')
            axes[1].set_title('CPU Outperforms GPU', fontsize=14, fontweight='bold', color='red')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(df_cpu_faster['description'], rotation=45, ha='right', fontsize=9)
            axes[1].legend()
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/category_comparison.png", dpi=300, bbox_inches='tight')
        print(f"✓ Category comparison saved to {self.output_dir}/category_comparison.png")
        plt.close()
        
        # === PLOT 2: Smooth Speedup Curves by Category ===
        fig, ax = plt.subplots(figsize=(14, 7))
        
        x_original = np.arange(len(df))
        x_smooth = np.linspace(0, len(df) - 1, 500)
        
        try:
            speedup_spline = CubicSpline(x_original, df['speedup'])
            speedup_smooth = speedup_spline(x_smooth)
            speedup_smooth = gaussian_filter1d(speedup_smooth, sigma=1.5)
            
            # Plot smooth curve
            ax.plot(x_smooth, speedup_smooth, '-', color='#2E86DE', 
                   linewidth=4, alpha=0.9, label='Interpolated Speedup')
            
            # Plot actual points with colors based on winner
            colors = ['#90EE90' if w == 'CPU' else '#4ECDC4' for w in df['winner']]
            ax.scatter(x_original, df['speedup'], s=200, c=colors, 
                      edgecolors='black', linewidth=2, zorder=5, alpha=0.9)
            
            # Fill regions
            ax.fill_between(x_smooth, 1, speedup_smooth, where=(speedup_smooth > 1), 
                           alpha=0.3, color='green', label='GPU Wins')
            ax.fill_between(x_smooth, speedup_smooth, 1, where=(speedup_smooth < 1), 
                           alpha=0.3, color='red', label='CPU Wins')
            
            # Reference line
            ax.axhline(y=1, color='black', linestyle='-', linewidth=2, alpha=0.7, label='Break-even')
            
        except Exception as e:
            print(f"Speedup interpolation warning: {e}")
            ax.plot(x_original, df['speedup'], 'o-', linewidth=2, markersize=10)
            ax.axhline(y=1, color='black', linestyle='-', linewidth=2)
        
        ax.set_xlabel('Simulation Index', fontsize=14, fontweight='bold')
        ax.set_ylabel('Speedup Factor (CPU/GPU)', fontsize=14, fontweight='bold')
        ax.set_title('Smooth Speedup Progression Across All Simulations', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=11, loc='best')
        ax.set_xticks(x_original)
        ax.set_xticklabels(range(1, len(df)+1))
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/smooth_speedup_all.png", dpi=300, bbox_inches='tight')
        print(f"✓ Smooth speedup curve saved to {self.output_dir}/smooth_speedup_all.png")
        plt.close()
        
        # === PLOT 3: Performance Ratio Heatmap ===
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create a matrix for heatmap
        metrics = ['CPU Time', 'GPU Time', 'Speedup', 'Winner Score']
        data_matrix = []
        
        for _, row in df.iterrows():
            winner_score = 1.0 if row['winner'] == 'GPU' else -1.0
            data_matrix.append([row['cpu_time'], row['gpu_time'], row['speedup'], winner_score])
        
        data_matrix = np.array(data_matrix).T
        
        # Normalize each row for better visualization
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data_normalized = scaler.fit_transform(data_matrix)
        
        im = ax.imshow(data_normalized, cmap='RdYlGn', aspect='auto', interpolation='bilinear')
        
        # Set ticks
        ax.set_xticks(np.arange(len(df)))
        ax.set_yticks(np.arange(len(metrics)))
        ax.set_xticklabels(df['description'], rotation=90, ha='right', fontsize=9)
        ax.set_yticklabels(metrics, fontsize=11)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Normalized Value', fontsize=11, fontweight='bold')
        
        ax.set_title('Performance Metrics Heatmap (Normalized)', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/performance_heatmap.png", dpi=300, bbox_inches='tight')
        print(f"✓ Performance heatmap saved to {self.output_dir}/performance_heatmap.png")
        plt.close()
        
        # === PLOT 4: Detailed Results Table ===
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = []
        for _, row in df.iterrows():
            improvement = ((row['cpu_time'] - row['gpu_time']) / row['cpu_time'] * 100)
            table_data.append([
                row['description'],
                row['category'],
                f"{row['cpu_time']:.4f}s",
                f"{row['gpu_time']:.4f}s",
                f"{row['speedup']:.2f}x",
                row['winner'],
                f"{improvement:.1f}%"
            ])
        
        table = ax.table(cellText=table_data,
                        colLabels=['Simulation', 'Category', 'CPU Time', 'GPU Time', 'Speedup', 'Winner', 'Improvement'],
                        cellLoc='left',
                        loc='center',
                        colWidths=[0.25, 0.12, 0.12, 0.12, 0.12, 0.10, 0.12])
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.8)
        
        # Color code based on winner
        for i in range(len(table_data)):
            winner = df.iloc[i]['winner']
            if winner == 'GPU':
                table[(i+1, 5)].set_facecolor('#90EE90')
            else:
                table[(i+1, 5)].set_facecolor('#FFB6C1')
            
            # Color code speedup
            speedup = df.iloc[i]['speedup']
            if speedup > 5:
                color = '#006400'  # Dark green
            elif speedup > 1:
                color = '#90EE90'  # Light green
            elif speedup > 0.5:
                color = '#FFFFE0'  # Light yellow
            else:
                color = '#FFB6C1'  # Light red
            table[(i+1, 4)].set_facecolor(color)
        
        # Style header
        for i in range(7):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Comprehensive Benchmark Results Table', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(f"{self.output_dir}/results_table.png", dpi=300, bbox_inches='tight')
        print(f"✓ Results table saved to {self.output_dir}/results_table.png")
        plt.close()
        
        plt.show()    

def main():
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║      JULIA CPU vs GPU COMPREHENSIVE BENCHMARK SUITE            ║
    ║                                                                ║
    ║  This script will:                                             ║
    ║  1. Discover CPU and GPU simulation scripts from directory    ║
    ║  2. Run each simulation and measure execution time             ║
    ║  3. Generate comprehensive performance visualizations          ║
    ║  4. Compare Standard vs Exception cases                        ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Check if Julia is installed
    try:
        result = subprocess.run(["julia", "--version"], 
                              capture_output=True, text=True)
        print(f"✓ Julia detected: {result.stdout.strip()}")
    except FileNotFoundError:
        print("✗ Error: Julia is not installed or not in PATH")
        print("  Please install Julia from https://julialang.org/downloads/")
        return
    
    # Initialize benchmark system
    simulations_dir = "D:\julia-cpu-gpu-benchmark suite\simulations"  # Change this if your directory is named differently
    
    if not os.path.exists(simulations_dir):
        print(f"✗ Error: Simulations directory '{simulations_dir}' not found!")
        print(f"  Please ensure your directory structure is:")
        print(f"    {simulations_dir}/")
        print(f"      Standard/")
        print(f"        CPU/  (contains .jl files)")
        print(f"        GPU/  (contains .jl files)")
        print(f"      Exceptions/")
        print(f"        CPU/  (contains .jl files)")
        print(f"        GPU/  (contains .jl files)")
        return
    
    # Discover simulation scripts using the standalone function
    print("\n[1/3] Discovering simulation scripts...")
    simulations = rb.discover_simulations(simulations_dir)
    
    if len(simulations) == 0:
        print("✗ No simulation scripts found!")
        return
    
    print(f"✓ Discovered {len(simulations)} simulation pairs")
    
    # Count by category
    standard_count = sum(1 for s in simulations if s['category'] == 'Standard')
    exceptions_count = sum(1 for s in simulations if s['category'] == 'Exceptions')
    
    print(f"  - Standard simulations:   {standard_count}")
    print(f"  - Exception simulations:  {exceptions_count}")
    
    print("\nFound simulations:")
    for sim in simulations:
        print(f"  [{sim['category']}] {sim['description']}")
    
    # Run benchmarks
    print("\n[2/3] Running benchmarks (this may take several minutes)...")
    output_dir = os.path.join(os.getcwd(), 'results')
    df = rb.run_benchmarks(simulations, output_dir=output_dir)
    
    if len(df) == 0:
        print("\n✗ No successful benchmarks completed")
        return
    
    # Create visualizations
    print("\n[3/3] Creating visualizations...")
    # visualization functions expect a `self` with `output_dir` and bound methods.
    viz_obj = types.SimpleNamespace()
    viz_obj.output_dir = output_dir
    # bind functions as methods so they receive viz_obj as `self`
    viz_obj.create_detailed_plots = types.MethodType(create_detailed_plots, viz_obj)
    viz_obj.visualize_results = types.MethodType(visualize_results, viz_obj)

    viz_obj.visualize_results(df)
    
    # Print summary
    gpu_wins = len(df[df['winner'] == 'GPU'])
    cpu_wins = len(df[df['winner'] == 'CPU'])
    
    print("\n" + "=" * 70)
    print("COMPREHENSIVE SUMMARY")
    print("=" * 70)
    print(f"Total simulations:        {len(df)}")
    print(f"Successful benchmarks:    {len(df)}/{len(simulations)}")
    print(f"\nWINNER BREAKDOWN:")
    print(f"  GPU Wins:               {gpu_wins} ({gpu_wins/len(df)*100:.1f}%)")
    print(f"  CPU Wins:               {cpu_wins} ({cpu_wins/len(df)*100:.1f}%)")
    
    df_standard = df[df['category'] == 'Standard']
    df_exceptions = df[df['category'] == 'Exceptions']
    
    if len(df_standard) > 0:
        print(f"\nSTANDARD CATEGORY:")
        print(f"  Count:                  {len(df_standard)}")
        print(f"  Average speedup:        {df_standard['speedup'].mean():.2f}x")
        print(f"  Best speedup:           {df_standard['speedup'].max():.2f}x")
        print(f"  ({df_standard.loc[df_standard['speedup'].idxmax(), 'description']})")
    
    if len(df_exceptions) > 0:
        print(f"\nEXCEPTIONS CATEGORY:")
        print(f"  Count:                  {len(df_exceptions)}")
        print(f"  Average speedup:        {df_exceptions['speedup'].mean():.2f}x")
        print(f"  Min speedup:            {df_exceptions['speedup'].min():.2f}x")
        print(f"  ({df_exceptions.loc[df_exceptions['speedup'].idxmin(), 'description']})")
    
    print(f"\nTIMING:")
    print(f"  Total CPU time:         {df['cpu_time'].sum():.2f}s")
    print(f"  Total GPU time:         {df['gpu_time'].sum():.2f}s")
    print(f"  Net difference:         {df['cpu_time'].sum() - df['gpu_time'].sum():.2f}s")
    
    print(f"\n✓ All results saved to '{output_dir}/' directory")
    print("=" * 70)

if __name__ == "__main__":
    main()