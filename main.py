import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.simpledialog as tsd
import cv2
import os
import csv
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import datetime
import time
import threading

# ─────────────────────────────────────────────
#  PATHS  (cross-platform)
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
HAAR_PATH       = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
TRAIN_IMG_DIR   = os.path.join(BASE_DIR, "TrainingImage")
TRAIN_LBL_DIR   = os.path.join(BASE_DIR, "TrainingImageLabel")
TRAINER_YML     = os.path.join(TRAIN_LBL_DIR, "Trainner.yml")
PSW_FILE        = os.path.join(TRAIN_LBL_DIR, "psd.txt")
STUDENT_DIR     = os.path.join(BASE_DIR, "StudentDetails")
STUDENT_CSV     = os.path.join(STUDENT_DIR, "StudentDetails.csv")
ATTEND_DIR      = os.path.join(BASE_DIR, "Attendance")

for d in [TRAIN_IMG_DIR, TRAIN_LBL_DIR, STUDENT_DIR, ATTEND_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
#  COLOUR PALETTE  (dark tech theme)
# ─────────────────────────────────────────────
BG      = "#0d0d0d"
PANEL   = "#111318"
CARD    = "#16181f"
ACCENT  = "#00e5ff"
ACCENT2 = "#7c4dff"
SUCCESS = "#00e676"
DANGER  = "#ff1744"
WARNING = "#ffd740"
TEXT    = "#e8eaf6"
MUTED   = "#545870"
BORDER  = "#1e2130"
FONT    = "Courier"

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def get_serial():
    if not os.path.isfile(STUDENT_CSV):
        return 1
    with open(STUDENT_CSV, "r") as f:
        rows = list(csv.reader(f))
    return max(1, (len(rows) // 2))

def total_registrations():
    if not os.path.isfile(STUDENT_CSV):
        return 0
    with open(STUDENT_CSV, "r") as f:
        rows = list(csv.reader(f))
    return max(0, (len(rows) // 2) - 1)

def get_password():
    if os.path.isfile(PSW_FILE):
        with open(PSW_FILE, "r") as f:
            return f.read().strip()
    return None

def set_password(pw):
    with open(PSW_FILE, "w") as f:
        f.write(pw)

# ─────────────────────────────────────────────
#  MAIN APP CLASS
# ─────────────────────────────────────────────
class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FaceID Attendance System")
        self.root.geometry("1280x760")
        self.root.resizable(True, True)
        self.root.configure(bg=BG)

        self._status_var  = tk.StringVar(value="System ready.")
        self._img_count   = tk.StringVar(value="0 images captured")
        self._reg_count   = tk.StringVar(value=f"{total_registrations()} Registered")
        self._camera_running = False

        self._build_ui()
        self._tick()

    # ── TICK ──────────────────────────────────
    def _tick(self):
        now = datetime.datetime.now()
        self._time_var.set(now.strftime("%H:%M:%S"))
        self._date_var.set(now.strftime("%A, %d %B %Y"))
        self.root.after(1000, self._tick)

    # ── BUILD UI ──────────────────────────────
    def _build_ui(self):
        self._time_var = tk.StringVar()
        self._date_var = tk.StringVar()

        # ── TOP BAR ──
        topbar = tk.Frame(self.root, bg=PANEL, height=64)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡", font=(FONT, 22, "bold"),
                 fg=ACCENT, bg=PANEL).pack(side="left", padx=(18, 6), pady=10)
        tk.Label(topbar, text="FaceID  Attendance", font=(FONT, 18, "bold"),
                 fg=TEXT, bg=PANEL).pack(side="left", pady=10)

        tk.Label(topbar, textvariable=self._time_var,
                 font=(FONT, 16, "bold"), fg=ACCENT, bg=PANEL).pack(side="right", padx=18)
        tk.Label(topbar, text=" | ", font=(FONT, 14), fg=MUTED, bg=PANEL).pack(side="right")
        tk.Label(topbar, textvariable=self._date_var,
                 font=(FONT, 13), fg=MUTED, bg=PANEL).pack(side="right", padx=4)

        # divider
        tk.Frame(self.root, bg=ACCENT, height=2).pack(fill="x")

        # ── MAIN BODY ──
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=16)

        # left sidebar
        sidebar = tk.Frame(body, bg=PANEL, width=260)
        sidebar.pack(side="left", fill="y", padx=(0, 16))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # right content
        content = tk.Frame(body, bg=BG)
        content.pack(side="left", fill="both", expand=True)
        self._build_content(content)

        # ── STATUSBAR ──
        statusbar = tk.Frame(self.root, bg=PANEL, height=32)
        statusbar.pack(fill="x", side="bottom")
        statusbar.pack_propagate(False)
        tk.Label(statusbar, text="● ", fg=SUCCESS, bg=PANEL,
                 font=(FONT, 10)).pack(side="left", padx=(12, 0))
        tk.Label(statusbar, textvariable=self._status_var,
                 fg=MUTED, bg=PANEL, font=(FONT, 10)).pack(side="left")
        tk.Label(statusbar, textvariable=self._reg_count,
                 fg=ACCENT2, bg=PANEL, font=(FONT, 10, "bold")).pack(side="right", padx=16)

    # ── SIDEBAR ───────────────────────────────
    def _build_sidebar(self, parent):
        tk.Label(parent, text="NAVIGATION", font=(FONT, 9, "bold"),
                 fg=MUTED, bg=PANEL).pack(anchor="w", padx=16, pady=(20, 8))

        nav_items = [
            ("▶  Take Attendance",  self._take_attendance_thread, ACCENT),
            ("◉  Register Student", self._show_register_tab,     ACCENT2),
            ("⚙  Train Model",      self._train_model,           WARNING),
            ("⬡  Change Password",  self._change_password,       MUTED),
            ("✕  Quit",             self.root.destroy,            DANGER),
        ]
        for label, cmd, color in nav_items:
            btn = tk.Button(parent, text=label, command=cmd,
                            font=(FONT, 11, "bold"), fg=color, bg=CARD,
                            bd=0, relief="flat", anchor="w", padx=16,
                            activebackground=BORDER, activeforeground=color,
                            cursor="hand2")
            btn.pack(fill="x", pady=3, padx=10)
            btn.bind("<Enter>", lambda e, b=btn, c=color: b.config(bg=BORDER))
            btn.bind("<Leave>", lambda e, b=btn: b.config(bg=CARD))

        # stats card
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16, pady=20)
        tk.Label(parent, text="STATS", font=(FONT, 9, "bold"),
                 fg=MUTED, bg=PANEL).pack(anchor="w", padx=16, pady=(0, 8))

        stats_card = tk.Frame(parent, bg=CARD, bd=0)
        stats_card.pack(fill="x", padx=10, pady=4)

        tk.Label(stats_card, textvariable=self._reg_count,
                 font=(FONT, 15, "bold"), fg=ACCENT, bg=CARD).pack(pady=(12, 2))
        tk.Label(stats_card, text="Students in database",
                 font=(FONT, 9), fg=MUTED, bg=CARD).pack(pady=(0, 12))

    # ── CONTENT AREA ──────────────────────────
    def _build_content(self, parent):
        self._notebook_frame = parent

        # ATTENDANCE TABLE
        self._table_frame = tk.Frame(parent, bg=BG)
        self._table_frame.pack(fill="both", expand=True)
        self._build_table(self._table_frame)

        # REGISTER PANEL (hidden initially)
        self._register_frame = tk.Frame(parent, bg=BG)
        self._build_register_panel(self._register_frame)

    # ── ATTENDANCE TABLE ──────────────────────
    def _build_table(self, parent):
        header = tk.Frame(parent, bg=BG)
        header.pack(fill="x", pady=(0, 12))
        tk.Label(header, text="Attendance Log", font=(FONT, 17, "bold"),
                 fg=TEXT, bg=BG).pack(side="left")
        tk.Label(header, textvariable=self._date_var,
                 font=(FONT, 11), fg=MUTED, bg=BG).pack(side="right")

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Custom.Treeview",
                        background=CARD, foreground=TEXT,
                        fieldbackground=CARD, rowheight=36,
                        font=(FONT, 11), borderwidth=0)
        style.configure("Custom.Treeview.Heading",
                        background=PANEL, foreground=ACCENT,
                        font=(FONT, 11, "bold"), relief="flat", borderwidth=0)
        style.map("Custom.Treeview",
                  background=[("selected", ACCENT2)],
                  foreground=[("selected", TEXT)])

        cols = ("id", "name", "date", "time")
        self.tv = ttk.Treeview(parent, columns=cols, show="headings",
                                style="Custom.Treeview", height=16)
        for col, width, label in [
            ("id",   80,  "ID"),
            ("name", 220, "NAME"),
            ("date", 180, "DATE"),
            ("time", 160, "TIME"),
        ]:
            self.tv.heading(col, text=label)
            self.tv.column(col, width=width, anchor="center")

        scroll = ttk.Scrollbar(parent, orient="vertical", command=self.tv.yview)
        self.tv.configure(yscrollcommand=scroll.set)

        self.tv.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self._load_today_attendance()

    def _load_today_attendance(self):
        for row in self.tv.get_children():
            self.tv.delete(row)
        date_str = datetime.datetime.now().strftime("%d-%m-%Y")
        path = os.path.join(ATTEND_DIR, f"Attendance_{date_str}.csv")
        if not os.path.isfile(path):
            return
        with open(path, "r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        data_rows = [r for r in rows[1:] if r and len(r) >= 7 and r[0].strip()]
        for i, row in enumerate(data_rows):
            tag = "even" if i % 2 == 0 else "odd"
            self.tv.insert("", "end",
                           values=(row[0], row[2], row[4], row[6]),
                           tags=(tag,))
        self.tv.tag_configure("even", background=CARD)
        self.tv.tag_configure("odd",  background=PANEL)

    # ── REGISTER PANEL ────────────────────────
    def _build_register_panel(self, parent):
        tk.Label(parent, text="Register New Student", font=(FONT, 17, "bold"),
                 fg=TEXT, bg=BG).pack(anchor="w", pady=(0, 20))

        form = tk.Frame(parent, bg=BG)
        form.pack(fill="x")

        # ID field
        tk.Label(form, text="Student ID", font=(FONT, 11, "bold"),
                 fg=MUTED, bg=BG).grid(row=0, column=0, sticky="w", pady=6)
        self._id_var = tk.StringVar()
        id_entry = tk.Entry(form, textvariable=self._id_var,
                            font=(FONT, 13), fg=TEXT, bg=CARD,
                            insertbackground=ACCENT, bd=0, relief="flat",
                            width=28)
        id_entry.grid(row=1, column=0, sticky="ew", ipady=10, padx=(0, 20))
        tk.Frame(form, bg=ACCENT, height=2).grid(row=2, column=0, sticky="ew", padx=(0, 20))

        # Name field
        tk.Label(form, text="Full Name", font=(FONT, 11, "bold"),
                 fg=MUTED, bg=BG).grid(row=0, column=1, sticky="w", pady=6)
        self._name_var = tk.StringVar()
        name_entry = tk.Entry(form, textvariable=self._name_var,
                              font=(FONT, 13), fg=TEXT, bg=CARD,
                              insertbackground=ACCENT, bd=0, relief="flat",
                              width=28)
        name_entry.grid(row=1, column=1, sticky="ew", ipady=10)
        tk.Frame(form, bg=ACCENT, height=2).grid(row=2, column=1, sticky="ew")

        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)

        # image count label
        self._img_label = tk.Label(parent, textvariable=self._img_count,
                                   font=(FONT, 12), fg=ACCENT, bg=BG)
        self._img_label.pack(anchor="w", pady=(20, 8))

        # progress bar
        style = ttk.Style()
        style.configure("Accent.Horizontal.TProgressbar",
                        troughcolor=CARD, background=ACCENT,
                        thickness=8, borderwidth=0)
        self._progress = ttk.Progressbar(parent, length=500, maximum=100,
                                          style="Accent.Horizontal.TProgressbar")
        self._progress.pack(anchor="w", pady=(0, 20))

        btn_row = tk.Frame(parent, bg=BG)
        btn_row.pack(anchor="w")

        self._cam_btn = tk.Button(btn_row, text="▶  Capture Images",
                                  command=self._take_images_thread,
                                  font=(FONT, 12, "bold"), fg=BG, bg=ACCENT,
                                  bd=0, relief="flat", padx=20, pady=10,
                                  activebackground=TEXT, cursor="hand2")
        self._cam_btn.pack(side="left", padx=(0, 12))

        self._train_btn = tk.Button(btn_row, text="⚙  Save & Train",
                                    command=self._train_model,
                                    font=(FONT, 12, "bold"), fg=BG, bg=ACCENT2,
                                    bd=0, relief="flat", padx=20, pady=10,
                                    activebackground=TEXT, cursor="hand2")
        self._train_btn.pack(side="left", padx=(0, 12))

        tk.Button(btn_row, text="← Back",
                  command=self._show_table_tab,
                  font=(FONT, 11), fg=MUTED, bg=BG,
                  bd=0, relief="flat", padx=16, pady=10,
                  cursor="hand2").pack(side="left")

    # ── TAB SWITCHING ─────────────────────────
    def _show_register_tab(self):
        self._table_frame.pack_forget()
        self._register_frame.pack(fill="both", expand=True)

    def _show_table_tab(self):
        self._register_frame.pack_forget()
        self._table_frame.pack(fill="both", expand=True)
        self._load_today_attendance()

    # ── STATUS ────────────────────────────────
    def _set_status(self, msg, color=None):
        self._status_var.set(msg)

    # ── TAKE IMAGES ───────────────────────────
    def _take_images_thread(self):
        t = threading.Thread(target=self._take_images, daemon=True)
        t.start()

    def _take_images(self):
        student_id   = self._id_var.get().strip()
        student_name = self._name_var.get().strip()

        if not student_id:
            messagebox.showerror("Missing", "Please enter a Student ID.")
            return
        if not student_name or not all(c.isalpha() or c == " " for c in student_name):
            messagebox.showerror("Missing", "Please enter a valid Name (letters only).")
            return
        if not os.path.isfile(HAAR_PATH):
            messagebox.showerror("Error", "Haar cascade file missing!")
            return

        # register in CSV
        serial = get_serial()
        cols = ["SERIAL NO.", "", "ID", "", "NAME"]
        exists = os.path.isfile(STUDENT_CSV)
        with open(STUDENT_CSV, "a+", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(cols)
            writer.writerow([serial, "", student_id, "", student_name])

        detector = cv2.CascadeClassifier(HAAR_PATH)
        cam = cv2.VideoCapture(0)
        sample_num = 0

        self._set_status(f"Capturing images for {student_name}...")
        self._cam_btn.config(state="disabled")

        while True:
            ret, frame = cam.read()
            if not ret:
                break
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                sample_num += 1
                fname = f"{student_name}.{serial}.{student_id}.{sample_num}.jpg"
                cv2.imwrite(os.path.join(TRAIN_IMG_DIR, fname), gray[y:y+h, x:x+w])
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 229, 255), 2)
                cv2.putText(frame, f"{student_name}  [{sample_num}/100]",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255), 2)

            cv2.putText(frame, "Press Q to stop", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Capturing Face Images", frame)

            pct = min(100, sample_num)
            self._progress["value"] = pct
            self._img_count.set(f"{sample_num} images captured")

            if cv2.waitKey(100) & 0xFF == ord("q") or sample_num >= 100:
                break

        cam.release()
        cv2.destroyAllWindows()
        self._cam_btn.config(state="normal")
        self._reg_count.set(f"{total_registrations()} Registered")
        self._set_status(f"✓ {sample_num} images captured for {student_name}")
        messagebox.showinfo("Done", f"Captured {sample_num} images for {student_name}!\nNow click 'Save & Train'.")

    # ── TRAIN MODEL ───────────────────────────
    def _train_model(self):
        key = get_password()
        if key is None:
            pw = tsd.askstring("Setup", "Set a new password:", show="*")
            if not pw:
                return
            set_password(pw)
            key = pw

        pw = tsd.askstring("Password Required", "Enter password to train model:", show="*")
        if pw is None:
            return
        if pw != key:
            messagebox.showerror("Wrong Password", "Incorrect password.")
            return

        if not os.path.isfile(HAAR_PATH):
            messagebox.showerror("Error", "Haar cascade missing!")
            return

        img_paths = [os.path.join(TRAIN_IMG_DIR, f)
                     for f in os.listdir(TRAIN_IMG_DIR)
                     if f.endswith(".jpg")]
        if not img_paths:
            messagebox.showerror("No Images", "Please capture images first!")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, ids = [], []
        for path in img_paths:
            img = Image.open(path).convert("L")
            faces.append(np.array(img, "uint8"))
            ids.append(int(os.path.basename(path).split(".")[1]))

        recognizer.train(faces, np.array(ids))
        recognizer.save(TRAINER_YML)
        self._set_status("✓ Model trained and saved successfully.")
        messagebox.showinfo("Success", "Model trained successfully!\nYou can now take attendance.")

    # ── TAKE ATTENDANCE ───────────────────────
    def _take_attendance_thread(self):
        t = threading.Thread(target=self._take_attendance, daemon=True)
        t.start()

    def _take_attendance(self):
        if not os.path.isfile(TRAINER_YML):
            messagebox.showerror("Model Missing",
                                 "No trained model found.\nPlease register students and train the model first.")
            return
        if not os.path.isfile(STUDENT_CSV):
            messagebox.showerror("Data Missing", "No student details found.")
            return
        if not os.path.isfile(HAAR_PATH):
            messagebox.showerror("Error", "Haar cascade missing!")
            return

        df         = pd.read_csv(STUDENT_CSV)
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_YML)
        cascade    = cv2.CascadeClassifier(HAAR_PATH)
        cam        = cv2.VideoCapture(0)
        font       = cv2.FONT_HERSHEY_SIMPLEX

        self._set_status("Taking attendance… press Q to stop.")
        marked = {}   # id -> (name, date, time)

        while True:
            ret, frame = cam.read()
            if not ret:
                break
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.2, 5)

            for (x, y, w, h) in faces:
                serial, conf = recognizer.predict(gray[y:y+h, x:x+w])
                ts   = time.time()
                date = datetime.datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
                tstr = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")

                if conf < 50:
                    rows = df.loc[df["SERIAL NO."] == serial]
                    if not rows.empty:
                        name = str(rows["NAME"].values[0])
                        sid  = str(rows["ID"].values[0])
                        color = (0, 230, 118)
                        label = f"{name}  ({conf:.0f})"
                        marked[sid] = (name, date, tstr)
                    else:
                        name, sid, color, label = "Unknown","?", (255,23,68), "Unknown"
                else:
                    name, sid, color, label = "Unknown","?", (255,23,68), "Unknown"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), font, 0.7, color, 2)

            cv2.putText(frame, "Press Q to stop", (10, 30), font, 0.8, (255,255,255), 2)
            cv2.imshow("FaceID — Taking Attendance", frame)
            if cv2.waitKey(1) == ord("q"):
                break

        cam.release()
        cv2.destroyAllWindows()

        if not marked:
            self._set_status("No faces recognised. Attendance not saved.")
            return

        # save to CSV
        date_str   = datetime.datetime.now().strftime("%d-%m-%Y")
        attend_csv = os.path.join(ATTEND_DIR, f"Attendance_{date_str}.csv")
        col_names  = ["Id", "", "Name", "", "Date", "", "Time"]
        write_header = not os.path.isfile(attend_csv)

        with open(attend_csv, "a+", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(col_names)
            for sid, (name, date, tstr) in marked.items():
                writer.writerow([sid, "", name, "", date, "", tstr])

        self._load_today_attendance()
        self._set_status(f"✓ Attendance saved — {len(marked)} student(s) marked.")
        messagebox.showinfo("Attendance Saved",
                            f"{len(marked)} student(s) marked present.\nDate: {date_str}")

    # ── CHANGE PASSWORD ───────────────────────
    def _change_password(self):
        key = get_password()
        if key:
            old = tsd.askstring("Verify", "Enter current password:", show="*")
            if old != key:
                messagebox.showerror("Wrong", "Incorrect password.")
                return
        new = tsd.askstring("New Password", "Enter new password:", show="*")
        if not new:
            return
        confirm = tsd.askstring("Confirm", "Confirm new password:", show="*")
        if new != confirm:
            messagebox.showerror("Mismatch", "Passwords do not match.")
            return
        set_password(new)
        messagebox.showinfo("Success", "Password changed successfully!")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = AttendanceApp(root)
    root.mainloop()
