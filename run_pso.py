from pso.optimizer import run_pso

FEATURES_PATH = "tinycnn_features.pt"
SAVE_PATH     = "pso_selected_model.pt"
PLOT_PATH     = "pso_results.png"

if __name__ == "__main__":
    run_pso(FEATURES_PATH, save_path=SAVE_PATH, plot_path=PLOT_PATH)
