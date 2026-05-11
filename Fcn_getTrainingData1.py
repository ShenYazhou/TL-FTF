import numpy as np

def getTrainingData_indices(train_indices, input_size=5, output_size=2):
    """
    Build training and test sets based on which FTF indices are chosen for training.

    Parameters
    ----------
    train_indices : list[int]
        List of FTF indices (1-based) to be used for training.
        The remaining FTF indices present in the loop become test.
    input_size : int
        Number of input features (default 5)
    output_size : int
        Number of outputs (default 2)

    Returns
    -------
    X_train, y_train, X_test, y_test : np.ndarray
        Training and test input/output arrays.
    """

    X_train = np.empty((0, input_size))
    y_train = np.empty((0, output_size))
    X_test  = np.empty((0, input_size))
    y_test  = np.empty((0, output_size))

    # Loop over available cases
    # If your 13 FTFs are case1,3,5,...,25:
    for idx in range(1, 26, 2):
        folder_path   = f'../input/data_turbulent/Dataset2/case{idx}/'

        filename_freq    = 'Flame_Transfer_Function/Frequency_Hz.txt'
        filename_ImagFTF = 'Flame_Transfer_Function/ImagFTF.txt'
        filename_RealFTF = 'Flame_Transfer_Function/RealFTF.txt'

        # load FTF data
        data_freq    = np.loadtxt(folder_path + filename_freq)
        data_ImagFTF = np.loadtxt(folder_path + filename_ImagFTF)
        data_RealFTF = np.loadtxt(folder_path + filename_RealFTF)

        # number of original frequencies
        (freq_number_org,) = data_freq.shape

        # Data augmentation in frequency dimension
        data_freq_org = data_freq
        freq_number = 500
        data_freq = np.linspace(data_freq[0], data_freq[-1], freq_number)

        data_X = np.zeros((freq_number, input_size))
        data_Y = np.zeros((freq_number, output_size))
        data_Y_org = np.zeros((freq_number_org, output_size))

        # load operating conditions
        data_phi          = np.loadtxt(folder_path + 'Operating_conditions/Equivalence_ratio.txt')
        data_flamelength  = np.loadtxt(folder_path + 'Operating_conditions/Flame_length_m.txt')
        data_bulkvelocity = np.loadtxt(folder_path + 'Operating_conditions/Port_velocity_m_s1.txt')
        data_power        = np.loadtxt(folder_path + 'Operating_conditions/Power_W.txt')
        data_h2           = np.loadtxt(folder_path + 'Operating_conditions/Volume_flow_rate_H2_SLPM.txt')
        data_ch4          = np.loadtxt(folder_path + 'Operating_conditions/Volume_flow_rate_C2H4_SLPM.txt')
        data_air          = np.loadtxt(folder_path + 'Operating_conditions/Volume_flow_rate_Air_SLPM.txt')

        # inputs
        data_X[:, 0] = np.ones(freq_number) * data_phi
        data_X[:, 1] = np.ones(freq_number) * (data_ch4 / (data_h2 + data_ch4))
        data_X[:, 2] = np.ones(freq_number) * data_bulkvelocity
        data_X[:, 3] = np.ones(freq_number) * (data_power / 1000.0)
        data_X[:, 4] = data_freq

        # outputs (FTF -> magnitude & unwrapped phase)
        FR_org = data_RealFTF + 1j * data_ImagFTF
        data_Y_org[:, 0] = np.abs(FR_org)
        data_Y_org[:, 1] = np.unwrap(np.angle(FR_org))

        # interpolate to augmented frequency grid
        data_Y[:, 0] = np.interp(data_freq, data_freq_org, data_Y_org[:, 0])
        data_Y[:, 1] = np.interp(data_freq, data_freq_org, data_Y_org[:, 1])

        # Define a 1-based FTF index for this case
        # idx = 1,3,5,...,25 -> ftf_id = 1..13
        ftf_id = (idx - 1) // 2 + 1

        # Decide train vs test based on ftf_id membership
        if ftf_id in train_indices:
            # this FTF goes to training set
            X_train = np.append(X_train, data_X, axis=0)
            y_train = np.append(y_train, data_Y, axis=0)
            print(f"train FTF {ftf_id} | phi={data_phi}, Ub={data_bulkvelocity}, P={data_power/1000}")
        else:
            # this FTF goes to test set
            X_test = np.append(X_test, data_X, axis=0)
            y_test = np.append(y_test, data_Y, axis=0)
            print(f"test FTF {ftf_id} | phi={data_phi}, Ub={data_bulkvelocity}, P={data_power/1000}")

    return X_train, y_train, X_test, y_test