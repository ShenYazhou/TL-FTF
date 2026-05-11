import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import json

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

import Fcn_getTrainingData1
import os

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
        return self.layers(x)
################################# Define NN ##########################################


def train_model_NoTL(ii, jj, size_idx, train_indices, comb_idx, number_ite1, data_error):

    hidden_sizes = [50 + ii * 2, 10 + jj * 2]

    input_size = 5
    output_size = 2

    model = MyModel(input_size, hidden_sizes, output_size)

    os.makedirs("output_final/model", exist_ok=True)
    os.makedirs("output_final/meta", exist_ok=True)

    init_model_path = f'output_final/model/Model_initNoTL_size{size_idx}_comb{comb_idx}_{ii}_{jj}.pth'
    best_model_path = f'output_final/model/Model_NoTL_size{size_idx}_comb{comb_idx}_{ii}_{jj}.pth'
    meta_path = f'output_final/meta/Meta_NoTL_size{size_idx}_comb{comb_idx}_{ii}_{jj}.json'

    ############################################################
    # Save initial random model BEFORE training
    ############################################################
    torch.save(model.state_dict(), init_model_path)

    ############################################################
    # Load fine-tuning dataset
    ############################################################
    X_train, y_train, X_test, y_test = Fcn_getTrainingData1.getTrainingData_indices(train_indices)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    ############################################################
    # Convert to torch
    ############################################################
    X_train = torch.Tensor(X_train)
    y_train = torch.Tensor(y_train)

    X_val = torch.Tensor(X_val)
    y_val = torch.Tensor(y_val)

    X_test = torch.Tensor(X_test)
    y_test = torch.Tensor(y_test)

    batch_size = 120

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size
    )

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size
    )

    ############################################################
    # Training
    ############################################################
    learning_rate = 0.0001
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    patience = 10
    best_val_loss = float('inf')
    counter = 0
    num_epochs = 2000

    best_epoch = -1
    epochs_ran = 0
    best_state = None

    for epoch in range(num_epochs):

        model.train()

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        ########################################################
        # Validation
        ########################################################
        model.eval()

        with torch.no_grad():
            val_loss = 0.0
            for inputs, targets in val_loader:
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()

        val_loss /= len(val_loader)
        epochs_ran = epoch + 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            counter = 0

            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, best_model_path)

        else:
            counter += 1

        if counter >= patience:
            break

    ############################################################
    # Load best model before testing
    ############################################################
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        model.load_state_dict(torch.load(best_model_path, map_location="cpu"))

    ############################################################
    # Testing
    ############################################################
    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            all_predictions.append(outputs)
            all_targets.append(targets)

    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    preds_np = all_predictions.numpy()
    targets_np = all_targets.numpy()

    mse = mean_squared_error(targets_np[:, :], preds_np[:, :])
    rmse = np.sqrt(mse) / (np.max(targets_np) - np.min(targets_np))

    print("Normalised RMSE:", rmse)
    print(f"Best epoch: {best_epoch}")
    print(f"Epochs ran: {epochs_ran}")

    ############################################################
    # Store into error array
    ############################################################
    idx = jj * number_ite1 + ii
    data_error[idx, 0] = ii
    data_error[idx, 1] = jj
    data_error[idx, 2] = rmse
    data_error[idx, 3] = best_epoch
    data_error[idx, 4] = epochs_ran
    data_error[idx, 5] = best_val_loss

    ############################################################
    # Save metadata
    ############################################################
    meta = {
        "size_idx": int(size_idx),
        "comb_idx": int(comb_idx),
        "ii": int(ii),
        "jj": int(jj),
        "hidden_sizes": hidden_sizes,
        "init_model_path": init_model_path,
        "best_model_path": best_model_path,
        "best_epoch": int(best_epoch),
        "epochs_ran": int(epochs_ran),
        "best_val_loss": float(best_val_loss),
        "rmse": float(rmse)
    }

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)


###########################################################################
##########################################################################

if __name__ == "__main__":

    ############################################################
    # SAME combinations as TL script
    ############################################################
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

    ############################################################

    for comb_idx, train_indices in enumerate(combinations, start=1):

        print(f"\n===== Training NoTL for size {size_idx} combination {comb_idx} =====")

        data_error = np.zeros((number_ite1*number_ite2, 6))

        for ii in range(0, number_ite1, 2):
            for jj in range(0, number_ite2, 2):

                train_model_NoTL(
                    ii,
                    jj,
                    size_idx,
                    train_indices,
                    comb_idx,
                    number_ite1,
                    data_error
                )

        # os.makedirs("output_final", exist_ok=True)

        # np.savetxt(
        #     f'output_final/Error_noTL_size{size_idx}_comb{comb_idx}.txt',
        #     data_error,
        #     header="ii jj nRMSE",
        #     comments=''
        # )
