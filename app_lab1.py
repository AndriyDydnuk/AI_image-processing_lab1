import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Model 
# -------------------------
class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# -------------------------
# Preprocess image to MNIST tensor
# -------------------------
def preprocess_for_mnist(pil_img: Image.Image) -> torch.Tensor:
    """
    Returns tensor (1,1,28,28) normalized like training.
    Handles common case: user image may be black digit on white background -> invert.
    """
    img = pil_img.convert("L")

    # Resize to 28x28 (MNIST size)
    img = img.resize((28, 28), Image.BILINEAR)

    
    arr = np.array(img).astype(np.float32) / 255.0
    mean_val = arr.mean()
    # If background is bright (mean high), invert to match MNIST style
    if mean_val > 0.5:
        img = ImageOps.invert(img)
        arr = np.array(img).astype(np.float32) / 255.0

    # To tensor (1,1,28,28)
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

    # Normalize as in training
    x = (x - 0.1307) / 0.3081
    return x


# -------------------------
# Tkinter App
# -------------------------
class MNISTApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer (PyTorch)")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_path = str(Path("./runs/mnist_cnn/best_model.pt"))

        self.current_pil = None
        self.current_photo = None

        # Top controls
        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=8)

        tk.Label(top, text=f"Device: {self.device}").pack(side="left")

        tk.Button(top, text="Обрати модель (.pt)", command=self.pick_model).pack(side="right", padx=5)
        tk.Button(top, text="Завантажити модель", command=self.load_model).pack(side="right", padx=5)

        # Middle controls
        mid = tk.Frame(root)
        mid.pack(fill="x", padx=10, pady=5)

        tk.Button(mid, text="Обрати зображення", command=self.open_image).pack(side="left")
        self.btn_predict = tk.Button(mid, text="Розпізнати", command=self.predict, state="disabled")
        self.btn_predict.pack(side="left", padx=8)

        self.lbl_status = tk.Label(mid, text="Статус: модель не завантажена")
        self.lbl_status.pack(side="left", padx=10)

        # Image preview + output
        body = tk.Frame(root)
        body.pack(fill="both", expand=True, padx=10, pady=8)

        self.img_label = tk.Label(body, text="(Тут буде зображення)", bd=2, relief="groove")
        self.img_label.pack(side="left", fill="both", expand=True)

        right = tk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=10)

        tk.Label(right, text="Результат:").pack(anchor="w")
        self.out = tk.Text(right, height=10, wrap="word")
        self.out.pack(fill="both", expand=True)

    def pick_model(self):
        path = filedialog.askopenfilename(
            title="Виберіть модель .pt",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")]
        )
        if path:
            self.model_path = path
            self.lbl_status.config(text=f"Статус: обрано {Path(path).name}")

    def load_model(self):
        p = Path(self.model_path)
        if not p.exists():
            messagebox.showerror("Помилка", f"Не знайдено файл моделі:\n{p}")
            return

        try:
            ckpt = torch.load(p, map_location=self.device)
            self.model = MNISTCNN().to(self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()

            self.lbl_status.config(text=f"Статус: модель завантажена ({p.name})")
            self.btn_predict.config(state="normal")

        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося завантажити модель:\n{e}")
            self.model = None
            self.btn_predict.config(state="disabled")
            self.lbl_status.config(text="Статус: модель не завантажена")

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Виберіть зображення",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            pil_img = Image.open(path)
            self.current_pil = pil_img

            preview = pil_img.copy()
            preview.thumbnail((320, 320))
            self.current_photo = ImageTk.PhotoImage(preview)
            self.img_label.config(image=self.current_photo, text="")

            self.out.delete("1.0", tk.END)
            self.out.insert(tk.END, f"Зображення: {path}\n")

        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося відкрити:\n{e}")

    def predict(self):
        if self.model is None:
            messagebox.showwarning("Увага", "Спочатку завантажте модель.")
            return
        if self.current_pil is None:
            messagebox.showwarning("Увага", "Спочатку оберіть зображення.")
            return

        try:
            x = preprocess_for_mnist(self.current_pil).to(self.device)

            with torch.inference_mode():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1).squeeze(0)
                pred = int(torch.argmax(probs).item())

                self.out.delete("1.0", tk.END)
                self.out.insert(tk.END, f"Прогнозована цифра: {pred}\n\n")
                self.out.insert(tk.END, "Ймовірності для кожної цифри:\n\n")

                probs_list = probs.tolist()

                for digit in range(10):
                    probability = probs_list[digit]
                    percent = probability * 100
                    self.out.insert(tk.END, f"{digit} : {probability:.4f}   ({percent:.2f}%)\n")

        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося розпізнати:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = MNISTApp(root)
    root.mainloop()