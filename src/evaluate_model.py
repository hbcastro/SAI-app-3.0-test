from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.evaluation.model_eval import evaluate_prediction
from utils.models.modeling import load_model, separate_inputs_outputs
from utils.data.io import load_parquet_data
from utils.models.modeling import save_to_json

if __name__ == "__main__":
    configure_logging()
    params = get_params()

    MODEL_PATH = params["model_path"]
    TRAIN_DATA_PATH = params["model_train_data_path"]
    VALID_DATA_PATH = params["model_valid_data_path"]
    TARGET = params["target"]

    FIGURES_FOLDER_PATH = params["figures_folder_path"]
    METRICS_FOLDER_PATH = params["metrics_folder_path"]

    train_data = load_parquet_data(TRAIN_DATA_PATH)

    train_inputs, train_targets = separate_inputs_outputs(train_data, TARGET)

    XGB_model = load_model(MODEL_PATH)

    errors = evaluate_prediction(
        train_inputs,
        train_targets,
        XGB_model,
        FIGURES_FOLDER_PATH,
        METRICS_FOLDER_PATH,
        "train",
    )

    save_to_json(errors, f"{METRICS_FOLDER_PATH}/")

    # Visualizar fit em teste e suas métricas
    # Salvar gráfico e json
