import csv
import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

DISPLAY_WIDTH = 800
CALIB_NAMES = ["X1", "X2", "Y1", "Y2"]
CALIB_COLORS = {"X1": "#e6194b", "X2": "#e6194b", "Y1": "#4363d8", "Y2": "#4363d8"}
DATASET_COLORS = [
    "#f58231", "#3cb44b", "#911eb4", "#42d4f4", "#f032e6",
    "#bfef45", "#9a6324", "#000075", "#808000", "#ffe119",
]

st.set_page_config(page_title="Plot Digitizer", layout="wide")


# session state
def new_dataset(name=None):
    idx = st.session_state.next_dataset_id
    st.session_state.next_dataset_id += 1
    return {
        "id": idx,
        "name": name or f"Dataset {idx}",
        "color": DATASET_COLORS[(idx - 1) % len(DATASET_COLORS)],
        "points": [],  # pixel coords on the original image
    }


def reset_project():
    st.session_state.calib = {name: None for name in CALIB_NAMES}
    st.session_state.next_dataset_id = 1
    st.session_state.datasets = [new_dataset()]
    st.session_state.active = 0
    st.session_state.editor_version += 1
    st.session_state.calib_target = "X1"


def init_state():
    defaults = {
        "image_hash": None,
        "last_click_time": None,
        "view": None,
        "editor_version": 0,
        "mode": "1. Calibrate axes",
        "calib_target": "X1",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "datasets" not in st.session_state:
        reset_project()


init_state()


# image loading
def load_image(file_bytes):
    img = Image.open(io.BytesIO(file_bytes))
    img.seek(0)  # first frame only
    img = ImageOps.exif_transpose(img)

    # convert 16 bit images to 8 bit
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        arr = np.array(img, dtype=np.float64)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))

    # put transparent images on a white background
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")


# calibration math
def to_axis_space(value, is_log):
    return np.log10(value) if is_log else value


def from_axis_space(value, is_log):
    return 10 ** value if is_log else value


def build_calibration(calib, values, x_log, y_log):
    missing = [n for n in CALIB_NAMES if calib[n] is None]
    if missing:
        return None, f"Click the remaining calibration point(s): {', '.join(missing)}"
    if values["X1"] == values["X2"]:
        return None, "X1 and X2 need different values."
    if values["Y1"] == values["Y2"]:
        return None, "Y1 and Y2 need different values."
    if x_log and (values["X1"] <= 0 or values["X2"] <= 0):
        return None, "A log x-axis needs X1 and X2 values greater than 0."
    if y_log and (values["Y1"] <= 0 or values["Y2"] <= 0):
        return None, "A log y-axis needs Y1 and Y2 values greater than 0."

    X1, X2, Y1, Y2 = (np.array(calib[n], dtype=float) for n in CALIB_NAMES)
    M = np.column_stack([X2 - X1, Y2 - Y1])  # axis directions
    if abs(np.linalg.det(M)) < 1e-6:
        return None, "The x-axis and y-axis points are parallel. Re-click them."

    Minv = np.linalg.inv(M)
    return {
        "M": M,
        "Minv": Minv,
        "k": np.array([(Minv @ X1)[0], (Minv @ Y1)[1]]),
        "x1": to_axis_space(values["X1"], x_log),
        "x2": to_axis_space(values["X2"], x_log),
        "y1": to_axis_space(values["Y1"], y_log),
        "y2": to_axis_space(values["Y2"], y_log),
        "x_log": x_log,
        "y_log": y_log,
    }, None


def pixel_to_data(px, py, cal):
    s, v = cal["Minv"] @ np.array([px, py], dtype=float) - cal["k"]
    x = cal["x1"] + s * (cal["x2"] - cal["x1"])
    y = cal["y1"] + v * (cal["y2"] - cal["y1"])
    return from_axis_space(x, cal["x_log"]), from_axis_space(y, cal["y_log"])


def data_to_pixel(x, y, cal):
    if (cal["x_log"] and x <= 0) or (cal["y_log"] and y <= 0):
        return None
    s = (to_axis_space(x, cal["x_log"]) - cal["x1"]) / (cal["x2"] - cal["x1"])
    v = (to_axis_space(y, cal["y_log"]) - cal["y1"]) / (cal["y2"] - cal["y1"])
    p = cal["M"] @ (np.array([s, v]) + cal["k"])
    return [float(p[0]), float(p[1])]


# handle the last click
def handle_click():
    click = st.session_state.get("image_click")
    view = st.session_state.view
    if not click or view is None:
        return
    if click.get("unix_time") == st.session_state.last_click_time:
        return  # already handled
    st.session_state.last_click_time = click.get("unix_time")

    # convert to original image pixels
    scale = view["crop_w"] / click["width"]
    px = view["left"] + click["x"] * scale
    py = view["top"] + click["y"] * scale

    if st.session_state.mode.startswith("1"):
        target = st.session_state.calib_target
        st.session_state.calib[target] = [px, py]
        # go to the next unset point
        remaining = [n for n in CALIB_NAMES if st.session_state.calib[n] is None]
        if remaining:
            st.session_state.calib_target = remaining[0]
    else:
        # make a dataset if there are none
        if not st.session_state.datasets:
            st.session_state.datasets.append(new_dataset())
            st.session_state.active = 0
        ds = st.session_state.datasets[st.session_state.active]
        ds["points"].append([px, py])
        st.session_state.editor_version += 1


handle_click()


# sidebar
with st.sidebar:
    st.header("1. Upload image")
    uploaded = st.file_uploader(
        "Graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"]
    )

    st.header("2. Axis labels")
    x_label = st.text_input("x-axis label", "x")
    y_label = st.text_input("y-axis label", "y")

    st.header("3. Calibration values")
    st.caption("Type the real values of the 4 points you click on the axes.")
    c1, c2 = st.columns(2)
    calib_values = {
        "X1": c1.number_input("X1 value", value=0.0, format="%g"),
        "X2": c2.number_input("X2 value", value=1.0, format="%g"),
        "Y1": c1.number_input("Y1 value", value=0.0, format="%g"),
        "Y2": c2.number_input("Y2 value", value=1.0, format="%g"),
    }
    x_log = st.checkbox("Log scale x-axis")
    y_log = st.checkbox("Log scale y-axis")

    st.header("4. Zoom")
    zoom = st.select_slider("Zoom", options=[1, 1.5, 2, 3, 4, 6, 8], value=1)
    pan_x = st.slider("Pan left / right (%)", 0, 100, 50, disabled=zoom == 1)
    pan_y = st.slider("Pan up / down (%)", 0, 100, 50, disabled=zoom == 1)


st.title("Plot Digitizer")

if uploaded is None:
    st.info("Upload an image of a graph in the sidebar to get started.")
    with st.expander("How to use this app", expanded=True):
        st.markdown(
            """
1. **Upload** a png, jpg, gif or tiff image of a graph.
2. **Calibrate:** click two points on the x-axis (X1, X2) and two on the
   y-axis (Y1, Y2) whose values you can read, then type those values in the
   sidebar. Tick *log scale* for logarithmic axes.
3. **Digitize:** switch to *Add data points* and click on the curve.
   Add a new dataset for each line.
4. **Fix mistakes** with *Undo*, or edit the table directly.
5. **Download** the CSV.
"""
        )
    st.stop()

# reset everything when a new image is uploaded
file_bytes = uploaded.getvalue()
image_hash = hashlib.md5(file_bytes).hexdigest()
if image_hash != st.session_state.image_hash:
    st.session_state.image_hash = image_hash
    reset_project()
    st.rerun()

try:
    image = load_image(file_bytes)
except Exception as err:
    st.error(f"Could not open this image: {err}")
    st.stop()

W, H = image.size
cal, cal_problem = build_calibration(st.session_state.calib, calib_values, x_log, y_log)


# crop and zoom the image
crop_w, crop_h = W / zoom, H / zoom
left = (W - crop_w) * pan_x / 100
top = (H - crop_h) * pan_y / 100
view_img = image.crop((round(left), round(top), round(left + crop_w), round(top + crop_h)))
left, top = round(left), round(top)
crop_w = view_img.width
display_h = max(1, round(view_img.height * DISPLAY_WIDTH / crop_w))
view_img = view_img.resize((DISPLAY_WIDTH, display_h), Image.LANCZOS)
scale = DISPLAY_WIDTH / crop_w


def to_display(p):
    return ((p[0] - left) * scale, (p[1] - top) * scale)


draw = ImageDraw.Draw(view_img)

# draw calibration markers
calib = st.session_state.calib
for a, b in (("X1", "X2"), ("Y1", "Y2")):
    if calib[a] and calib[b]:
        draw.line([to_display(calib[a]), to_display(calib[b])], fill=CALIB_COLORS[a], width=1)
for name in CALIB_NAMES:
    if calib[name]:
        x, y = to_display(calib[name])
        col = CALIB_COLORS[name]
        draw.line([(x - 9, y), (x + 9, y)], fill=col, width=2)
        draw.line([(x, y - 9), (x, y + 9)], fill=col, width=2)
        draw.text((x + 6, y + 4), name, fill=col)

# draw data points
for i, ds in enumerate(st.session_state.datasets):
    r = 6 if i == st.session_state.active else 4
    for p in ds["points"]:
        x, y = to_display(p)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"], outline="black")

st.session_state.view = {"left": left, "top": top, "crop_w": crop_w}


# main layout
img_col, ctrl_col = st.columns([3, 2], gap="large")

with ctrl_col:
    st.radio("Mode", ["1. Calibrate axes", "2. Add data points"], key="mode", horizontal=True)

    if st.session_state.mode.startswith("1"):
        # calibration controls
        st.session_state.calib_target = st.radio(
            "Next click places",
            CALIB_NAMES,
            index=CALIB_NAMES.index(st.session_state.calib_target),
            horizontal=True,
            help="X1 and X2 go on the x-axis, Y1 and Y2 on the y-axis.",
        )
        status = " · ".join(f"{n} {'✅' if calib[n] else '⬜'}" for n in CALIB_NAMES)
        st.write(status)
        if st.button("Reset calibration"):
            st.session_state.calib = {n: None for n in CALIB_NAMES}
            st.session_state.calib_target = "X1"
            st.rerun()
        if cal:
            st.success("Calibration done. Switch to **2. Add data points**.")
        else:
            st.warning(cal_problem)
        st.caption(
            "Tip: pick points far apart (for example the first and last tick "
            "labels) for better accuracy. Rotated scans are fine, because the "
            "axis directions come from your clicks."
        )
    else:
        # dataset controls
        datasets = st.session_state.datasets
        if not cal:
            st.warning(f"Calibration not finished: {cal_problem}")

        if datasets:
            names = [f"{d['name']} ({len(d['points'])} pts)" for d in datasets]
            st.session_state.active = min(st.session_state.active, len(datasets) - 1)
            st.session_state.active = st.selectbox(
                "Active dataset (clicks go here)",
                range(len(datasets)),
                index=st.session_state.active,
                format_func=lambda i: names[i],
            )
            active = datasets[st.session_state.active]
            new_name = st.text_input(
                "Dataset name", active["name"], key=f"name_{active['id']}"
            )
            if new_name and new_name != active["name"]:
                active["name"] = new_name
                st.rerun()
            st.markdown(
                f"Colour: <span style='color:{active['color']};font-size:1.4em'>●</span>",
                unsafe_allow_html=True,
            )

        b1, b2, b3 = st.columns(3)
        if b1.button("➕ New dataset", use_container_width=True):
            datasets.append(new_dataset())
            st.session_state.active = len(datasets) - 1
            st.session_state.editor_version += 1
            st.rerun()
        if b2.button("↩️ Undo point", use_container_width=True, disabled=not datasets):
            if active["points"]:
                active["points"].pop()
                st.session_state.editor_version += 1
                st.rerun()
        if b3.button("🗑️ Delete dataset", use_container_width=True, disabled=not datasets):
            datasets.pop(st.session_state.active)
            st.session_state.active = max(0, st.session_state.active - 1)
            st.session_state.editor_version += 1
            st.rerun()

        # editable table
        if datasets and cal:
            st.subheader(f"Points in {active['name']}")
            st.caption("Edit a value, delete a row, or add a row and the marks update.")
            values = [pixel_to_data(px, py, cal) for px, py in active["points"]]
            table = pd.DataFrame(values, columns=[x_label, y_label], dtype=float)
            edited = st.data_editor(
                table,
                num_rows="dynamic",
                use_container_width=True,
                key=f"editor_{active['id']}_{st.session_state.editor_version}",
            )
            edited = edited.dropna()
            changed = edited.shape != table.shape or not np.allclose(
                edited.to_numpy(dtype=float), table.to_numpy(dtype=float), rtol=1e-9
            )
            if changed:
                new_points, skipped = [], 0
                for x, y in edited.to_numpy(dtype=float):
                    p = data_to_pixel(x, y, cal)
                    if p is None:
                        skipped += 1
                    else:
                        new_points.append(p)
                if skipped:
                    st.toast(f"Skipped {skipped} row(s): log axes need values > 0")
                active["points"] = new_points
                st.session_state.editor_version += 1
                st.rerun()

with img_col:
    hint = (
        f"Click to place **{st.session_state.calib_target}**"
        if st.session_state.mode.startswith("1")
        else "Click on the data points"
    )
    st.markdown(hint)
    streamlit_image_coordinates(view_img, key="image_click", width="stretch", cursor="crosshair")
    st.caption(f"Image size: {W} × {H} px · Zoom {zoom}×")


# csv export
def build_csv_rows(datasets, cal):
    columns = []
    for ds in datasets:
        pts = [pixel_to_data(px, py, cal) for px, py in ds["points"]]
        columns.append((ds["name"], pts))
    rows = [
        [cell for name, _ in columns for cell in (name, "")],
        [cell for _ in columns for cell in (x_label, y_label)],
    ]
    longest = max((len(pts) for _, pts in columns), default=0)
    for i in range(longest):
        row = []
        for _, pts in columns:
            row += [f"{pts[i][0]:.6g}", f"{pts[i][1]:.6g}"] if i < len(pts) else ["", ""]
        rows.append(row)
    return rows


st.divider()
st.subheader("All data (CSV preview)")
if cal and st.session_state.datasets:
    rows = build_csv_rows(st.session_state.datasets, cal)
    headers = [f"{i // 2 + 1}. {rows[0][2 * (i // 2)]} | {label}" for i, label in enumerate(rows[1])]
    preview = pd.DataFrame(rows[2:], columns=headers)
    st.dataframe(preview, use_container_width=True, hide_index=True)

    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    st.download_button(
        "⬇️ Download CSV",
        buffer.getvalue(),
        file_name="digitized_data.csv",
        mime="text/csv",
        type="primary",
    )
else:
    st.info("Finish the calibration and add some points to see the data here.")