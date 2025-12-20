"""
Progress indicators and resource monitoring for FRACTURE Explorer
"""

from shiny import ui
import psutil
import os
from datetime import datetime

def get_loading_spinner_css():
    """CSS for loading spinner overlay"""
    return """
    /* Loading spinner overlay */
    .loading-overlay {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.5);
        display: flex;
        justify-content: center;
        align-items: center;
        z-index: 9999;
        display: none;
    }

    .loading-overlay.active {
        display: flex;
    }

    .spinner-container {
        background: rgba(255, 255, 255, 0.9);
        padding: 30px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }

    .spinner {
        border: 4px solid #f3f3f3;
        border-top: 4px solid #3498db;
        border-radius: 50%;
        width: 50px;
        height: 50px;
        animation: spin 1s linear infinite;
        margin: 0 auto 15px;
    }

    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    .loading-text {
        font-size: 16px;
        color: #333;
        font-weight: 500;
    }

    /* Inline loading indicator for specific elements */
    .inline-spinner {
        display: inline-block;
        border: 3px solid rgba(255, 255, 255, 0.3);
        border-top: 3px solid #fff;
        border-radius: 50%;
        width: 20px;
        height: 20px;
        animation: spin 0.8s linear infinite;
        margin-left: 10px;
        vertical-align: middle;
    }

    /* Pulse animation for buttons during processing */
    .btn-processing {
        animation: pulse 1.5s ease-in-out infinite;
        pointer-events: none;
        opacity: 0.7;
    }

    @keyframes pulse {
        0%, 100% { opacity: 0.7; }
        50% { opacity: 0.9; }
    }
    """

def create_loading_spinner():
    """Create a loading spinner overlay component"""
    return ui.div(
        ui.div(
            ui.div(class_="spinner"),
            ui.div("Processing...", class_="loading-text", id="loading-message"),
            class_="spinner-container"
        ),
        class_="loading-overlay",
        id="loading-overlay"
    )

def get_resource_monitor_css():
    """CSS for resource monitor"""
    return """
    /* Resource Monitor Styles */
    .resource-monitor {
        position: fixed;
        bottom: 10px;
        right: 10px;
        background: rgba(0, 0, 0, 0.85);
        color: #fff;
        padding: 10px 15px;
        border-radius: 8px;
        font-family: monospace;
        font-size: 11px;
        z-index: 1000;
        min-width: 200px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
    }

    .resource-monitor.light-mode {
        background: rgba(255, 255, 255, 0.95);
        color: #333;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }

    .resource-monitor h4 {
        margin: 0 0 8px 0;
        font-size: 12px;
        font-weight: bold;
        border-bottom: 1px solid rgba(255, 255, 255, 0.3);
        padding-bottom: 5px;
    }

    .resource-monitor.light-mode h4 {
        border-bottom: 1px solid rgba(0, 0, 0, 0.2);
    }

    .resource-stat {
        display: flex;
        justify-content: space-between;
        margin: 4px 0;
        line-height: 1.4;
    }

    .resource-label {
        color: #aaa;
    }

    .resource-monitor.light-mode .resource-label {
        color: #666;
    }

    .resource-value {
        font-weight: bold;
        color: #4CAF50;
    }

    .resource-value.warning {
        color: #FFC107;
    }

    .resource-value.danger {
        color: #F44336;
    }

    .progress-bar-container {
        width: 100%;
        height: 4px;
        background: rgba(255, 255, 255, 0.2);
        border-radius: 2px;
        overflow: hidden;
        margin-top: 3px;
    }

    .resource-monitor.light-mode .progress-bar-container {
        background: rgba(0, 0, 0, 0.1);
    }

    .progress-bar {
        height: 100%;
        background: #4CAF50;
        transition: width 0.3s ease;
    }

    .progress-bar.warning {
        background: #FFC107;
    }

    .progress-bar.danger {
        background: #F44336;
    }
    """

def get_system_resources():
    """Get current system resource usage"""
    process = psutil.Process(os.getpid())

    return {
        'cpu_percent': psutil.cpu_percent(interval=0.1),
        'memory_percent': process.memory_percent(),
        'memory_mb': process.memory_info().rss / 1024 / 1024,
        'threads': process.num_threads(),
        'timestamp': datetime.now().strftime("%H:%M:%S")
    }

def format_resource_display(resources):
    """Format resources for display"""
    cpu = resources['cpu_percent']
    mem = resources['memory_percent']
    mem_mb = resources['memory_mb']

    # Determine status colors
    cpu_class = "danger" if cpu > 80 else "warning" if cpu > 50 else ""
    mem_class = "danger" if mem > 80 else "warning" if mem > 50 else ""

    return {
        'cpu': f"{cpu:.1f}%",
        'cpu_class': cpu_class,
        'cpu_width': min(cpu, 100),
        'memory': f"{mem:.1f}%",
        'memory_mb': f"{mem_mb:.0f} MB",
        'memory_class': mem_class,
        'memory_width': min(mem, 100),
        'threads': resources['threads'],
        'timestamp': resources['timestamp']
    }
