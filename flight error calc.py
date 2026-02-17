import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from openpyxl import load_workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.drawing.image import Image
import matplotlib.pyplot as plt

# =========================================================
# Load XYZ data
# =========================================================
def load_xyz(path):
    df = pd.read_excel(path)
    df.columns = df.columns.str.lower()
    return df[['x', 'y', 'z']].to_numpy()

# =========================================================
# Detect motion start and stop
# =========================================================
def detect_motion_indices(traj, speed_threshold=0.01, window=5):
    velocity = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    moving = velocity > speed_threshold

    start = 0
    for i in range(len(moving) - window):
        if moving[i:i + window].all():
            start = i
            break

    stop = len(traj) - 1
    for i in range(len(moving) - 1, window, -1):
        if moving[i - window:i].all():
            stop = i
            break

    return start, stop

# =========================================================
# Resample trajectory
# =========================================================
def resample_trajectory(traj, n_samples):
    t_old = np.linspace(0, 1, len(traj))
    t_new = np.linspace(0, 1, n_samples)
    interp = interp1d(t_old, traj, axis=0, kind='linear')
    return interp(t_new)

# =========================================================
# Main processing
# =========================================================
def align_flights(file1, file2, output_excel, duration_sec=20):
    traj1 = load_xyz(file1)
    traj2 = load_xyz(file2)

    s1, e1 = detect_motion_indices(traj1)
    s2, e2 = detect_motion_indices(traj2)

    traj1 = traj1[s1:e1]
    traj2 = traj2[s2:e2]

    n = max(len(traj1), len(traj2))
    traj1 = resample_trajectory(traj1, n)
    traj2 = resample_trajectory(traj2, n)

    time = np.linspace(0, duration_sec, n)

    # =====================================================
    # Error calculation
    # =====================================================
    error_xyz = traj1 - traj2
    error_3d = np.linalg.norm(error_xyz, axis=1)
    error_xy = np.linalg.norm(error_xyz[:, :2], axis=1)

    # =====================================================
    # Error statistics
    # =====================================================
    stats = {
        "Metric": [
            "Mean 3D Error",
            "RMSE 3D Error",
            "Max 3D Error",
            "Mean XY Error",
            "RMSE XY Error",
            "Max XY Error",
            "Duration (s)",
            "Number of Samples"
        ],
        "Value": [
            error_3d.mean(),
            np.sqrt(np.mean(error_3d ** 2)),
            error_3d.max(),
            error_xy.mean(),
            np.sqrt(np.mean(error_xy ** 2)),
            error_xy.max(),
            duration_sec,
            n
        ]
    }

    df_stats = pd.DataFrame(stats)

    # =====================================================
    # Output aligned data
    # =====================================================
    df = pd.DataFrame({
        'time_s': time,
        'x_1': traj1[:, 0],
        'y_1': traj1[:, 1],
        'z_1': traj1[:, 2],
        'x_2': traj2[:, 0],
        'y_2': traj2[:, 1],
        'z_2': traj2[:, 2],
        'error_xy': error_xy,
        'error_3d': error_3d
    })

    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Aligned_Flight_Data')
        df_stats.to_excel(writer, index=False, sheet_name='Error_Statistics')

    # =====================================================
    # Create TRUE 2D flight path plot
    # =====================================================
    plt.figure(figsize=(6, 6))
    plt.plot(traj1[:, 0], traj1[:, 1], label='Flight Path 1')
    plt.plot(traj2[:, 0], traj2[:, 1], label='Flight Path 2')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('2D Flight Path Comparison')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    img_path = "flight_path_2d.png"
    plt.savefig(img_path, dpi=150)
    plt.close()

    # =====================================================
    # Add Excel charts
    # =====================================================
    wb = load_workbook(output_excel)
    ws = wb['Aligned_Flight_Data']
    nrows = ws.max_row - 1
    cats = Reference(ws, min_col=1, min_row=2, max_row=nrows + 1)

    # XYZ vs Time
    chart_xyz = LineChart()
    chart_xyz.title = "X, Y, Z vs Time (Both Flights)"
    chart_xyz.x_axis.title = "Time (s)"
    chart_xyz.y_axis.title = "Position"

    data_xyz = Reference(ws, min_col=2, max_col=7, min_row=1, max_row=nrows + 1)
    chart_xyz.add_data(data_xyz, titles_from_data=True)
    chart_xyz.set_categories(cats)

    ws_xyz = wb.create_sheet("XYZ_vs_Time")
    ws_xyz.add_chart(chart_xyz, "B2")

    # Error vs Time
    chart_err = LineChart()
    chart_err.title = "3D Position Error vs Time"
    chart_err.x_axis.title = "Time (s)"
    chart_err.y_axis.title = "Error"

    err_ref = Reference(ws, min_col=9, min_row=1, max_row=nrows + 1)
    chart_err.add_data(err_ref, titles_from_data=True)
    chart_err.set_categories(cats)

    ws_err = wb.create_sheet("Error_vs_Time")
    ws_err.add_chart(chart_err, "B2")

    # Insert 2D flight path image
    ws_img = wb.create_sheet("2D_Flight_Path")
    ws_img.add_image(Image(img_path), "A1")

    wb.save(output_excel)

    # =====================================================
    # Console summary
    # =====================================================
    print("Alignment complete")
    print("Mean 3D error:", error_3d.mean())
    print("RMSE 3D error:", np.sqrt(np.mean(error_3d ** 2)))
    print("Max 3D error:", error_3d.max())

# =========================================================
# RUN HERE
# =========================================================
if __name__ == "__main__":
    align_flights(
        "/home/isr-lab-03/carroll/Data/Carroll Random2 Mocap.xlsx",
        "/home/isr-lab-03/carroll/Data/Carroll_Random 2_LH.xlsx" ,
        "/home/isr-lab-03/carroll/Data/flight_path_Data_Random2.xlsx" ,
        duration_sec=20
    )
