from gwo.optimizer import run_gwo

FEATURES_PATH = "tinycnn_features.pt"
SAVE_PATH     = "gwo_selected_model.pt"
PLOT_PATH     = "gwo_results.png"

if __name__ == "__main__":
    run_gwo(FEATURES_PATH, save_path=SAVE_PATH, plot_path=PLOT_PATH)
