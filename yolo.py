import os
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import numpy as np

# Define paths to the processed images and the CSV file
processed_dir = 'tested'
csv_file = 'project/csv_file.csv'


print("Images found in try:", os.listdir('try'))

# Non-Maximum Suppression function
def non_maximum_suppression(boxes, confidences, overlap_thresh=0.3):
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)
    confidences = np.array(confidences)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(confidences)[::-1]

    pick = []

    while len(idxs) > 0:
        i = idxs[0]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[1:]])
        yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]])
        yy2 = np.minimum(y2[i], y2[idxs[1:]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[1:]]

        idxs = idxs[np.where(overlap <= overlap_thresh)[0] + 1]

    return pick

class CraterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crater Detection")
        
        # Set the background color of the main window
        self.root.configure(bg='lightblue')

        # Main Frame to hold image and plot
        self.main_frame = ttk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Frame for image
        self.image_frame = ttk.Frame(self.main_frame)
        self.image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Canvas for image display
        self.canvas_width = 1000
        self.canvas_height = 1000
        self.canvas = tk.Canvas(self.image_frame, width=self.canvas_width, height=self.canvas_height, bg='lightblue')
        self.canvas.pack(side=tk.TOP, fill='both', expand=True)

        # Frame for plot
        self.plot_frame = ttk.Frame(self.main_frame)
        self.plot_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        # Setup initial plot
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        self.bar_plot = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.bar_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Customize plot appearance
        self.ax.set_facecolor('lightblue')  # Set plot background to light blue
        self.fig.patch.set_facecolor('lightblue')  # Set figure background to light blue

        self.current_image_idx = 0
        self.images = []
        self.crater_losses = []
        self.displayed_indices = []

        self.load_images_and_losses()

        # Debug: Print out how many images were loaded
        print(f"Loaded {len(self.images)} images.")

        if self.images:
            self.show_image(self.current_image_idx)
        else:
            print("No images to display.")

    def load_images_and_losses(self):
        self.images = []
        self.crater_losses = []

        # Load the CSV file with loss data
        #

        df_losses = pd.read_csv(csv_file)

        for fname in os.listdir(processed_dir):
            img_path = os.path.join(processed_dir, fname)
            
            if not os.path.isfile(img_path):
                print(f"Warning: Image file '{img_path}' not found.")
                continue
            
            image = cv2.imread(img_path)
            if image is None:
                print(f"Error: Unable to read image file '{img_path}'.")
                continue

            # Check if the image exists in the loss CSV
            if fname in df_losses['Image'].values:
                loss = df_losses.loc[df_losses['Image'] == fname, 'Loss'].values[0]
            else:
                loss = None
                print(f"Warning: Loss value for {fname} not found.")

            # Simulate detection results (replace with actual detection logic)
            boxes = [[100, 100, 200, 200], [110, 110, 210, 210]]  # Example bounding boxes
            confidences = [0.9, 0.8]  # Example confidence scores

            # Apply NMS
            indices = non_maximum_suppression(boxes, confidences)
            filtered_boxes = [boxes[i] for i in indices]
            filtered_confidences = [confidences[i] for i in indices]

            self.images.append((image, loss, filtered_boxes, filtered_confidences))
            if loss is not None:
                self.crater_losses.append(loss)
            else:
                self.crater_losses.append(0)  # Append 0 if no loss value is found

        # Debug: Print out loaded losses
        print("Loaded losses:", self.crater_losses)

    def show_image(self, idx):
        if idx >= len(self.images):
            print(f"Error: Image index {idx} out of bounds.")
            return

        image, loss, boxes, confidences = self.images[idx]

        if image is None:
            print(f"Error: Image data is empty for index {idx}.")
            return

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        
        # Draw bounding boxes from NMS on the image
        for (box, confidence) in zip(boxes, confidences):
            x1, y1, x2, y2 = box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
            cv2.putText(image, f'{confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Resize image to fit within the canvas
        image = Image.fromarray(image)
        image = self.resize_image(image, self.canvas_width, self.canvas_height)
        
        # Create a light blue background image
        background = Image.new('RGB', (self.canvas_width, self.canvas_height), 'lightblue')
        
        # Paste the image on top of the background
        background.paste(image, (0, 0))
        
        photo = ImageTk.PhotoImage(image=background)

        self.canvas.delete("all")  # Clear previous image
        self.canvas.create_image(self.canvas_width // 2, self.canvas_height // 2, anchor=tk.CENTER, image=photo)
        self.canvas.image = photo  # Keep reference to avoid garbage collection

        # Update plot
        self.update_plot(idx)

        # Schedule the next image update
        self.root.after(1000, self.next_image)

    def resize_image(self, image, max_width, max_height):
        # Resize image to fit within max_width and max_height while maintaining aspect ratio
        original_width, original_height = image.size

        width_ratio = max_width / original_width
        height_ratio = max_height / original_height
        scale_ratio = min(width_ratio, height_ratio)

        new_width = int(original_width * scale_ratio)
        new_height = int(original_height * scale_ratio)

        return image.resize((new_width, new_height), Image.LANCZOS)

    def update_plot(self, idx):
        if idx not in self.displayed_indices:
            self.displayed_indices.append(idx)

        # Update bar plot with all displayed images
        self.ax.clear()
        indices = self.displayed_indices
        losses = [self.crater_losses[i] for i in indices]

        self.ax.bar(indices, losses, color='red')  # Set bar color to red
        self.ax.set_xlabel("Image Index")
        self.ax.set_ylabel("Loss")
        self.ax.set_title("Crater Detection Loss vs. Image Index")

        # Redraw the plot
        self.bar_plot.draw()

    def next_image(self):
        # Debug: Print the current index and image count
     class CraterApp:
        def __init__(self, root):
            self.root = root
        self.root.title("Crater Detection")
        
        # Set the background color of the main window
        self.root.configure(bg='lightblue')

        # Main Frame to hold image and plot
        self.main_frame = ttk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Frame for image
        self.image_frame = ttk.Frame(self.main_frame)
        self.image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Canvas for image display
        self.canvas_width = 1000
        self.canvas_height = 1000
        self.canvas = tk.Canvas(self.image_frame, width=self.canvas_width, height=self.canvas_height, bg='lightblue')
        self.canvas.pack(side=tk.TOP, fill='both', expand=True)

        # Frame for plot
        self.plot_frame = ttk.Frame(self.main_frame)
        self.plot_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        # Setup initial plot
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        self.bar_plot = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.bar_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Customize plot appearance
        self.ax.set_facecolor('lightblue')  # Set plot background to light blue
        self.fig.patch.set_facecolor('lightblue')  # Set figure background to light blue

        self.current_image_idx = 0
        self.images = []
        self.crater_losses = []
        self.displayed_indices = []

        self.load_images_and_losses()

        # Debug: Print out how many images were loaded
        print(f"Loaded {len(self.images)} images.")

        if self.images:
            self.show_image(self.current_image_idx)
        else:
            print("No images to display.")

    def load_images_and_losses(self):
        self.images = []
        self.crater_losses = []

        # Load the CSV file with loss data
        #

        df_losses = pd.read_csv(csv_file)

        for fname in os.listdir(processed_dir):
            img_path = os.path.join(processed_dir, fname)
            
            if not os.path.isfile(img_path):
                # print(f"Warning: Image file '{img_path}' not found.")
                continue
            
            image = cv2.imread(img_path)
            if image is None:
                # print(f"Error: Unable to read image file '{img_path}'.")
                continue

            # Check if the image exists in the loss CSV
            if fname in df_losses['Image'].values:
                loss = df_losses.loc[df_losses['Image'] == fname, 'Loss'].values[0]
            else:
                loss = None
                print(f"Warning: Loss value for {fname} not found.")

            # Simulate detection results (replace with actual detection logic)
            boxes = [[100, 100, 200, 200], [110, 110, 210, 210]]  # Example bounding boxes
            confidences = [0.9, 0.8]  # Example confidence scores

            # Apply NMS
            indices = non_maximum_suppression(boxes, confidences)
            filtered_boxes = [boxes[i] for i in indices]
            filtered_confidences = [confidences[i] for i in indices]

            self.images.append((image, loss, filtered_boxes, filtered_confidences))
            if loss is not None:
                self.crater_losses.append(loss)
            else:
                self.crater_losses.append(0)  # Append 0 if no loss value is found

        # Debug: Print out loaded losses
        print("Loaded losses:", self.crater_losses)

    def show_image(self, idx):
        if idx >= len(self.images):
            print(f"Error: Image index {idx} out of bounds.")
            return

        image, loss, boxes, confidences = self.images[idx]

        if image is None:
            print(f"Error: Image data is empty for index {idx}.")
            return

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        
        # Draw bounding boxes from NMS on the image
        for (box, confidence) in zip(boxes, confidences):
            x1, y1, x2, y2 = box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
            cv2.putText(image, f'{confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Resize image to fit within the canvas
        image = Image.fromarray(image)
        image = self.resize_image(image, self.canvas_width, self.canvas_height)
        
        # Create a light blue background image
        background = Image.new('RGB', (self.canvas_width, self.canvas_height), 'lightblue')
        
        # Paste the image on top of the background
        background.paste(image, (0, 0))
        
        photo = ImageTk.PhotoImage(image=background)

        self.canvas.delete("all")  # Clear previous image
        self.canvas.create_image(self.canvas_width // 2, self.canvas_height // 2, anchor=tk.CENTER, image=photo)
        self.canvas.image = photo  # Keep reference to avoid garbage collection

        # Update plot
        self.update_plot(idx)

        # Schedule the next image update
        self.root.after(1000, self.next_image)

    def resize_image(self, image, max_width, max_height):
        # Resize image to fit within max_width and max_height while maintaining aspect ratio
        original_width, original_height = image.size

        width_ratio = max_width / original_width
        height_ratio = max_height / original_height
        scale_ratio = min(width_ratio, height_ratio)

        new_width = int(original_width * scale_ratio)
        new_height = int(original_height * scale_ratio)

        return image.resize((new_width, new_height), Image.LANCZOS)

    def update_plot(self, idx):
        if idx not in self.displayed_indices:
            self.displayed_indices.append(idx)

        # Update bar plot with all displayed images
        self.ax.clear()
        indices = self.displayed_indices
        losses = [self.crater_losses[i] for i in indices]

        self.ax.bar(indices, losses, color='red')  # Set bar color to red
        self.ax.set_xlabel("Image Index")
        self.ax.set_ylabel("Loss")
        self.ax.set_title("Crater Detection Loss vs. Image Index")

        # Redraw the plot
        self.bar_plot.draw()

    def next_image(self):
        # Print the current index and image count
        print(f"Displaying image {self.current_image_idx + 1}/{len(self.images)}")
        self.current_image_idx += 1

        # self.current_image_idx = (self.current_image_idx + 1) % len(self.images)
        if self.current_image_idx < len(self.images):
            self.show_image(self.current_image_idx)

if __name__ == "__main__":
    root = tk.Tk()
    app = CraterApp(root)
    root.mainloop()
