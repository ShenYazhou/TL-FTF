import copy
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import Fcn_getTrainingData1
from optuna.trial import Trial
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)

################################## Define NN ######################################
class MyModel(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super(MyModel, self).__init__()

        layers = []
        for i in range(len(layer_sizes)):
            if i == 0:
                layers.append(nn.Linear(input_size, layer_sizes[i]))
            else:
                layers.append(nn.Linear(layer_sizes[i-1], layer_sizes[i]))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(layer_sizes[-1], output_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.layers(x)
        return x
################################# Define NN ##########################################

def main_train_model(ii, jj, train_indices, size_idx, comb_idx, scaler,
                     train_loader_P, val_loader_P,
                     number_ite1, data_error):
    """
    Train + fine-tune one model for a given (ii, jj) architecture and a given
    train_indices combination (comb_idx).
    """

    start_time = time.time()

    hidden_sizes = [50 + ii * 2, 10 + jj * 2]
    input_size = 5
    output_size = 2

    model = MyModel(input_size, hidden_sizes, output_size)

    os.makedirs("output_final/model", exist_ok=True)
    os.makedirs("output_final/meta", exist_ok=True)

    pretrain_model_path = (
        f'output_final/model/Model_pretrainexp_size{size_idx}_comb{comb_idx}_{ii}_{jj}.pth'
    )
    finetune_model_path = (
        f'output_final/model/Model_withTLexp_size{size_idx}_comb{comb_idx}_{ii}_{jj}.pth'
    )

    # =========================================================
    # Pretraining
    # =========================================================
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002)

    patience = 10
    best_pretrain_val_loss = float('inf')
    counter = 0
    num_epochs = 1000

    best_pretrain_epoch = -1
    pretrain_epochs_ran = 0
    best_pretrain_state = None

    for epoch in range(num_epochs):
        model.train()
        for inputs, targets in train_loader_P:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for inputs, targets in val_loader_P:
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
        val_loss /= len(val_loader_P)

        pretrain_epochs_ran = epoch + 1

        if val_loss < best_pretrain_val_loss:
            best_pretrain_val_loss = val_loss
            best_pretrain_epoch = epoch + 1
            counter = 0
            best_pretrain_state = copy.deepcopy(model.state_dict())
        else:
            counter += 1

        if counter >= patience:
            break

    # Save and reload best pretrained model
    if best_pretrain_state is not None:
        torch.save(best_pretrain_state, pretrain_model_path)
        model.load_state_dict(best_pretrain_state)
    else:
        torch.save(model.state_dict(), pretrain_model_path)

    # =========================================================
    # Fine-tuning
    # =========================================================
    model.train()

    X_train, y_train, X_test, y_test = Fcn_getTrainingData1.getTrainingData_indices(train_indices)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    X_train = torch.Tensor(X_train)
    y_train = torch.Tensor(y_train)
    X_val = torch.Tensor(X_val)
    y_val = torch.Tensor(y_val)
    X_test = torch.Tensor(X_test)
    y_test = torch.Tensor(y_test)

    batch_size = 120
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    learning_rate = 0.0001
    patience = 10
    best_finetune_val_loss = float('inf')
    counter = 0

    transfered_model = model
    criterion = nn.MSELoss()
    optimizer = optim.Adam(transfered_model.parameters(), lr=learning_rate)

    num_epochs = 2000
    best_finetune_epoch = -1
    finetune_epochs_ran = 0
    best_finetune_state = None

    for epoch in range(num_epochs):
        transfered_model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = transfered_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        transfered_model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for inputs, targets in val_loader:
                outputs = transfered_model(inputs)
                val_loss += criterion(outputs, targets).item()
        val_loss /= len(val_loader)

        finetune_epochs_ran = epoch + 1

        if val_loss < best_finetune_val_loss:
            best_finetune_val_loss = val_loss
            best_finetune_epoch = epoch + 1
            counter = 0
            best_finetune_state = copy.deepcopy(transfered_model.state_dict())
            torch.save(best_finetune_state, finetune_model_path)
        else:
            counter += 1

        if counter >= patience:
            break

    # Load best fine-tuned model before testing
    if best_finetune_state is not None:
        transfered_model.load_state_dict(best_finetune_state)
    else:
        transfered_model.load_state_dict(torch.load(finetune_model_path, map_location="cpu"))

    # =========================================================
    # Testing
    # =========================================================
    transfered_model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = transfered_model(inputs)
            all_predictions.append(outputs)
            all_targets.append(targets)

    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    preds_np = all_predictions.numpy()
    targets_np = all_targets.numpy()

    mse = mean_squared_error(targets_np[:, :], preds_np[:, :])
    rmse = np.sqrt(mse) / (np.max(targets_np) - np.min(targets_np))

    print("Normalised RMSE after normalizing:", rmse)
    print(f"Pretraining best epoch: {best_pretrain_epoch}")
    print(f"Pretraining epochs ran: {pretrain_epochs_ran}")
    print(f"Fine-tuning best epoch: {best_finetune_epoch}")
    print(f"Fine-tuning epochs ran: {finetune_epochs_ran}")

    # Store into error array
    idx = jj * number_ite1 + ii
    data_error[idx, 0] = ii
    data_error[idx, 1] = jj
    data_error[idx, 2] = rmse

    # Save metadata
    meta = {
        "size_idx": int(size_idx),
        "comb_idx": int(comb_idx),
        "ii": int(ii),
        "jj": int(jj),
        "hidden_sizes": hidden_sizes,
        "pretrain_model_path": pretrain_model_path,
        "finetune_model_path": finetune_model_path,
        "best_epoch_pretrain": int(best_pretrain_epoch),
        "epochs_ran_pretrain": int(pretrain_epochs_ran),
        "best_val_loss_pretrain": float(best_pretrain_val_loss),
        "best_epoch_finetune": int(best_finetune_epoch),
        "epochs_ran_finetune": int(finetune_epochs_ran),
        "best_val_loss_finetune": float(best_finetune_val_loss),
        "rmse": float(rmse)
    }

    meta_path = f'output_final/meta/Meta_withTLexp_size{size_idx}_comb{comb_idx}_{ii}_{jj}.json'
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)


if __name__ == "__main__":

    # Combinations of FTF indices used as TRAINING
    size_idx = 2

    if size_idx == 1:
        combinations = [
            [2, 11],
            [1, 13],
            [3, 12],
            [4, 10],
            [8, 13],
            [2, 9],
            [7, 12],
            [1, 10],
            [6, 11],
            [9, 13],
            [5, 12],
            [3, 11],
            [4, 9],
            [7, 10],
            [2, 13],
            [1, 8],
            [6, 12],
            [5, 10],
            [8, 11],
            [4, 13],
            [3, 9],
            [7, 11],
            [2, 12],
            [1, 9],
            [6, 13],
            [5, 11],
            [8, 10],
            [4, 12],
            [3, 13],
            [7, 9],
            [2, 10],
            [1, 11],
            [6, 9],
            [5, 13],
            [8, 12],
            [4, 11],
            [3, 10],
            [7, 13],
            [2, 8],
            [1, 12],
            [6, 10],
            [5, 9],
            [8, 13],
            [4, 8],
            [3, 11],
            [7, 12],
            [2, 9],
            [1, 10],
            [6, 13],
            [5, 8]
        ]
    elif size_idx == 2:
        combinations = [
            [1, 2, 4, 8, 13],
            [3, 5, 7, 9, 11],
            [2, 6, 8, 10, 12],
            [1, 4, 5, 9, 13],
            [2, 3, 7, 11, 12],
            [1, 6, 8, 10, 11],
            [4, 5, 6, 9, 12],
            [2, 7, 8, 11, 13],
            [1, 3, 5, 10, 12],
            [4, 6, 7, 9, 13],
            [1, 2, 6, 11, 12],
            [3, 4, 8, 9, 10],
            [2, 5, 7, 12, 13],
            [1, 4, 6, 8, 11],
            [3, 5, 9, 10, 13],
            [2, 4, 7, 8, 12],
            [1, 5, 6, 9, 11],
            [3, 4, 10, 12, 13],
            [2, 6, 7, 8, 9],
            [1, 3, 5, 11, 13],
            [4, 5, 7, 10, 12],
            [2, 3, 6, 8, 11],
            [1, 4, 9, 12, 13],
            [5, 6, 7, 8, 10],
            [2, 3, 9, 11, 12],
            [1, 4, 5, 6, 13],
            [3, 7, 8, 10, 11],
            [2, 4, 6, 9, 12],
            [1, 5, 7, 11, 13],
            [3, 4, 8, 9, 12],
            [2, 5, 6, 10, 13],
            [1, 3, 7, 8, 12],
            [4, 6, 9, 11, 13],
            [2, 3, 5, 8, 10],
            [1, 4, 7, 9, 11],
            [5, 6, 8, 12, 13],
            [2, 4, 5, 7, 10],
            [1, 3, 6, 9, 12],
            [7, 8, 9, 10, 11],
            [2, 5, 6, 11, 12],
            [1, 4, 8, 10, 13],
            [3, 5, 7, 9, 12],
            [2, 6, 8, 11, 13],
            [1, 3, 4, 5, 10],
            [6, 7, 9, 12, 13],
            [2, 4, 8, 10, 11],
            [1, 5, 6, 7, 12],
            [3, 4, 9, 11, 13],
            [2, 5, 7, 8, 12],
            [1, 6, 9, 10, 11]
        ]

    elif size_idx == 3:
        combinations = [
            [1, 3, 4, 5, 6, 7, 9, 10, 11, 12],
            [1, 2, 3, 4, 5, 6, 7, 8, 10, 12],
            [1, 2, 3, 4, 5, 8, 10, 11, 12, 13],
            [3, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 5, 6, 7, 9, 10, 12, 13],
            [1, 2, 4, 6, 7, 8, 9, 10, 12, 13],
            [1, 2, 3, 5, 6, 7, 8, 9, 11, 13],
            [1, 3, 6, 7, 8, 9, 10, 11, 12, 13],
            [1, 4, 6, 7, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 6, 7, 8, 9, 10, 11],
            [1, 3, 4, 5, 6, 7, 8, 10, 11, 13],
            [2, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [2, 4, 5, 6, 7, 8, 9, 10, 12, 13],
            [2, 3, 4, 5, 6, 7, 9, 11, 12, 13],
            [1, 2, 4, 5, 7, 8, 9, 10, 11, 13],
            [1, 2, 4, 5, 6, 7, 9, 10, 12, 13],
            [1, 2, 3, 4, 6, 8, 9, 11, 12, 13],
            [1, 2, 3, 4, 6, 7, 8, 10, 12, 13],
            [2, 3, 4, 5, 7, 8, 9, 10, 11, 13],
            [1, 2, 3, 5, 6, 8, 9, 10, 12, 13],
            [2, 3, 4, 5, 7, 8, 9, 11, 12, 13],
            [1, 2, 4, 6, 7, 8, 10, 11, 12, 13],
            [2, 4, 6, 7, 8, 9, 10, 11, 12, 13],
            [1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
            [1, 2, 3, 4, 7, 8, 9, 10, 11, 12],
            [1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
            [1, 3, 4, 5, 6, 7, 8, 10, 11, 12],
            [1, 2, 3, 4, 5, 6, 7, 9, 10, 11],
            [1, 3, 4, 5, 6, 8, 9, 11, 12, 13],
            [1, 3, 4, 5, 6, 8, 9, 10, 11, 12],
            [1, 2, 3, 6, 7, 8, 9, 10, 12, 13],
            [1, 3, 4, 6, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 6, 7, 8, 9, 12, 13],
            [1, 2, 5, 6, 7, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 5, 6, 7, 9, 11, 12],
            [2, 3, 5, 6, 7, 8, 9, 11, 12, 13],
            [3, 4, 5, 6, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 5, 7, 8, 9, 10, 11],
            [1, 2, 3, 6, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 5, 7, 9, 10, 12, 13],
            [1, 2, 3, 5, 6, 7, 9, 10, 11, 12],
            [2, 3, 4, 6, 7, 8, 9, 10, 12, 13],
            [1, 2, 3, 4, 5, 7, 8, 10, 11, 12],
            [1, 3, 4, 5, 7, 8, 9, 10, 11, 13],
            [1, 2, 4, 5, 6, 7, 8, 10, 12, 13],
            [1, 2, 3, 4, 6, 7, 9, 10, 12, 13],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 11],
            [1, 2, 3, 4, 5, 6, 9, 10, 11, 12],
            [1, 3, 4, 5, 8, 9, 10, 11, 12, 13],
            [1, 2, 3, 4, 5, 6, 8, 9, 10, 13]
        ]


    number_ite1 = 30
    number_ite2 = 30

    # Pretrain data
    data_X = np.loadtxt("./input/pretrain_data/input.txt")
    data_Y = np.loadtxt("./input/pretrain_data/output.txt")

    X_train_P, X_temp_P, y_train_P, y_temp_P = train_test_split(
        data_X, data_Y, test_size=0.3, random_state=42
    )
    X_val_P, X_test_P, y_val_P, y_test_P = train_test_split(
        X_temp_P, y_temp_P, test_size=0.5, random_state=42
    )

    scaler = StandardScaler()
    X_train_P = scaler.fit_transform(X_train_P)
    X_val_P = scaler.transform(X_val_P)
    X_test_P = scaler.transform(X_test_P)

    X_train_P = torch.Tensor(X_train_P)
    y_train_P = torch.Tensor(y_train_P)
    X_val_P = torch.Tensor(X_val_P)
    y_val_P = torch.Tensor(y_val_P)
    X_test_P = torch.Tensor(X_test_P)
    y_test_P = torch.Tensor(y_test_P)

    batch_size = 1200
    train_dataset_P = TensorDataset(X_train_P, y_train_P)
    train_loader_P = DataLoader(train_dataset_P, batch_size=batch_size, shuffle=True)
    val_dataset_P = TensorDataset(X_val_P, y_val_P)
    val_loader_P = DataLoader(val_dataset_P, batch_size=batch_size)
    test_dataset_P = TensorDataset(X_test_P, y_test_P)
    test_loader_P = DataLoader(test_dataset_P, batch_size=batch_size)

    for comb_idx, train_indices in enumerate(combinations, start=1):

        print(f"\n================= Training for size {size_idx} combination {comb_idx}: train_indices = {train_indices} =================")

        # if only storing ii, jj, rmse:
        data_error = np.zeros((number_ite1 * number_ite2, 3))

        # if storing more info, use something like this instead:
        # data_error = np.zeros((number_ite1 * number_ite2, 9))

        for ii in range(0, number_ite1, 2):
            for jj in range(0, number_ite2, 2):
                main_train_model(
                    ii, jj,
                    train_indices=train_indices,
                    size_idx=size_idx,
                    comb_idx=comb_idx,
                    scaler=scaler,
                    train_loader_P=train_loader_P,
                    val_loader_P=val_loader_P,
                    number_ite1=number_ite1,
                    data_error=data_error
                )

        os.makedirs("output_final", exist_ok=True)
        np.savetxt(
            f'output_final/Error_withTLexp_size{size_idx}_comb{comb_idx}.txt',
            data_error,
            header="ii jj nRMSE",
            comments=''
        )