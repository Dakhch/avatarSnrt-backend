import numpy as np


def process_npy_file(npy_path):
    """
    Charge un fichier .npy du dataset MSL et retourne les frames
    au format attendu par Avatar.js.

    Format du fichier : (T, 75, 3)
    - T  : nombre de frames
    - 75 : keypoints (0-32 pose, 33-53 main gauche, 54-74 main droite)
    - 3  : coordonnées (x, y, z)
    """
    data = np.load(npy_path, allow_pickle=True).astype(np.float32)

    # Vérifier le format
    if data.ndim == 2:
        # Format (T, 225) → reshape en (T, 75, 3)
        T = data.shape[0]
        data = data.reshape(T, 75, 3)
    elif data.ndim == 3:
        # Format (T, 75, 3) → déjà bon
        pass
    else:
        raise ValueError(f"Format inattendu: {data.shape}")

    frames = []
    for frame in data:
        # frame shape: (75, 3)

        nose          = frame[0]
        left_shoulder = frame[11]
        right_shoulder= frame[12]
        left_elbow    = frame[13]
        right_elbow   = frame[14]
        left_wrist    = frame[15]
        right_wrist   = frame[16]
        left_hip      = frame[23]
        right_hip     = frame[24]

        # Mains (21 points chacune)
        left_hand  = frame[33:54]   # 21 points
        right_hand = frame[54:75]   # 21 points

        # Vérifier si les mains ont des données non-nulles
        left_hand_visible  = bool(np.any(left_hand != 0))
        right_hand_visible = bool(np.any(right_hand != 0))

        frame_data = {
            "nose":            nose.tolist(),
            "left_shoulder":   left_shoulder.tolist(),
            "right_shoulder":  right_shoulder.tolist(),
            "left_elbow":      left_elbow.tolist(),
            "right_elbow":     right_elbow.tolist(),
            "left_wrist":      left_wrist.tolist(),
            "right_wrist":     right_wrist.tolist(),
            "left_hip":        left_hip.tolist(),
            "right_hip":       right_hip.tolist(),
            "left_hand":       left_hand.tolist() if left_hand_visible else None,
            "right_hand":      right_hand.tolist() if right_hand_visible else None,
            "left_hand_visible":  left_hand_visible,
            "right_hand_visible": right_hand_visible,
        }

        frames.append(frame_data)

    return frames