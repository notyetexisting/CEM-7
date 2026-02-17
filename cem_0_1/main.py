import sys
from .cem.gui.main_window import main as launch_gui

def main():
    print("CEM 0.1: Advanced Demographic & Economic Evolutionary Model")
    print("Launching Desktop Application...")

    # Check if we should run in CLI mode (optional)
    if "--cli" in sys.argv:
        print("CLI mode not yet implemented for CEM 0.1. Please use the GUI.")
    else:
        try:
            launch_gui()
        except Exception as e:
            print(f"Error launching GUI: {e}")
            print("Ensure you have a display environment configured.")

if __name__ == "__main__":
    main()
