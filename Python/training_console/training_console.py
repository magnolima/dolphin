#!/usr/bin/env python3
"""
PascalGPT Training Console
A real-time training controller and visualizer with dynamic parameter updates
"""

import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os
import webbrowser
from datetime import datetime
from pathlib import Path
import tempfile


class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        
        # Mousewheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")


class DynamicUpdateEditor(tk.Toplevel):
    """Editor for dynamic parameter updates (Safe Patch)"""
    def __init__(self, parent, run_dir):
        super().__init__(parent)
        self.title("Dynamic Params (Safe Patch)")
        self.geometry("600x700")
        self.run_dir = run_dir
        
        # Data
        self.epoch_settings = []
        
        self.setup_ui()
        self.load_defaults()
    
    def setup_ui(self):
        # Toolbar
        toolbar = ttk.Frame(self, padding=5)
        toolbar.pack(fill=tk.X)
        
        ttk.Label(toolbar, text="Version:").pack(side=tk.LEFT, padx=5)
        self.w_version = ttk.Spinbox(toolbar, from_=1, to=1000, width=10)
        self.w_version.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(toolbar, text="Apply Update", command=self.apply_update).pack(side=tk.LEFT, padx=20)
        
        self.status_label = ttk.Label(toolbar, text="", foreground="blue")
        self.status_label.pack(side=tk.RIGHT, padx=10)
        
        # Main scrollable area
        container = ScrollableFrame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        main = container.scrollable_frame
        
        # Apply At dropdown
        apply_frame = ttk.LabelFrame(main, text="Apply Settings", padding=10)
        apply_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(apply_frame, text="Apply At:").pack(side=tk.LEFT, padx=5)
        self.w_apply_at = ttk.Combobox(apply_frame, 
            values=["epoch_boundary", "step_boundary"], 
            state="readonly", width=20)
        self.w_apply_at.pack(side=tk.LEFT, padx=5)
        
        # General Section
        gen_frame = ttk.LabelFrame(main, text="General", padding=10)
        gen_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.w_log_level = self.add_field(gen_frame, "LogLevel", "combobox", 
            values=["full", "normal", "none"])
        
        # Training Section
        train_frame = ttk.LabelFrame(main, text="Training", padding=10)
        train_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.w_lr = self.add_field(train_frame, "LearningRate", "entry")
        self.w_wd = self.add_field(train_frame, "WeightDecay", "entry")
        self.w_dropout = self.add_field(train_frame, "Dropout", "entry")
        self.w_clip = self.add_field(train_frame, "GradientClipNorm", "entry")
        self.w_log_every = self.add_field(train_frame, "LogEveryNSteps", "spinbox", from_=1, to=1000)
        self.w_save_every = self.add_field(train_frame, "SaveEveryNSteps", "spinbox", from_=0, to=100000)
        self.w_ema_span = self.add_field(train_frame, "EmaSpan", "spinbox", from_=1, to=1000)
        
        # Epoch Settings Section
        epoch_frame = ttk.LabelFrame(main, text="Epoch Settings (Override)", padding=10)
        epoch_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.epoch_container = ttk.Frame(epoch_frame)
        self.epoch_container.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(epoch_frame, text="+ Add Epoch Setting", 
                  command=self.add_epoch_row).pack(pady=5)
    
    def add_field(self, parent, label, widget_type="entry", **kwargs):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        
        ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
        
        if widget_type == "spinbox":
            widget = ttk.Spinbox(row, **kwargs)
        elif widget_type == "combobox":
            widget = ttk.Combobox(row, **kwargs)
        else:
            widget = ttk.Entry(row, **kwargs)
        
        widget.pack(side=tk.LEFT, fill=tk.X, expand=True)
        return widget
    
    def add_epoch_row(self, data=None):
        row_idx = len(self.epoch_settings)
        frame = ttk.Frame(self.epoch_container, borderwidth=1, relief="solid", padding=5)
        frame.pack(fill=tk.X, pady=2)
        
        # Header
        h = ttk.Frame(frame)
        h.pack(fill=tk.X)
        ttk.Label(h, text=f"Setting #{row_idx+1}", font=("", 8, "bold")).pack(side=tk.LEFT)
        btn = ttk.Button(h, text="Remove", command=lambda f=frame: self.remove_epoch_row(f), width=8)
        btn.pack(side=tk.RIGHT)
        
        # Fields
        f_ep = self.add_field(frame, "Epoch", "spinbox", from_=1, to=100)
        f_lr = self.add_field(frame, "LearningRate", "entry")
        f_wd = self.add_field(frame, "WeightDecay", "entry")
        f_dr = self.add_field(frame, "Dropout", "entry")
        
        if data:
            f_ep.set(data.get('Epoch', 1))
            f_lr.insert(0, str(data.get('LearningRate', '')))
            f_wd.insert(0, str(data.get('WeightDecay', '')))
            f_dr.insert(0, str(data.get('Dropout', '')))
        else:
            f_ep.set(row_idx + 1)
        
        self.epoch_settings.append({
            'frame': frame,
            'epoch': f_ep, 'lr': f_lr, 'wd': f_wd, 'dropout': f_dr
        })
    
    def remove_epoch_row(self, frame_widget):
        frame_widget.destroy()
        self.epoch_settings = [x for x in self.epoch_settings if x['frame'].winfo_exists()]
    
    def load_defaults(self):
        """Load defaults - try to load from config.json if available"""
        self.w_version.set(1)
        self.w_apply_at.set("epoch_boundary")
        
        # Try to load config.json from run directory
        if self.run_dir and os.path.isdir(self.run_dir):
            config_path = os.path.join(self.run_dir, "config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        cfg = json.load(f)
                    
                    # Load General section
                    general = cfg.get('General', {})
                    if 'LogLevel' in general:
                        self.w_log_level.set(general['LogLevel'])
                    else:
                        self.w_log_level.set("full")
                    
                    # Load Training section
                    train = cfg.get('Training', {})
                    if 'LearningRate' in train:
                        self.set_val(self.w_lr, train['LearningRate'])
                    if 'WeightDecay' in train:
                        self.set_val(self.w_wd, train['WeightDecay'])
                    if 'Dropout' in train:
                        self.set_val(self.w_dropout, train['Dropout'])
                    if 'GradientClipNorm' in train:
                        self.set_val(self.w_clip, train['GradientClipNorm'])
                    if 'LogEveryNSteps' in train:
                        self.set_val(self.w_log_every, train['LogEveryNSteps'])
                    if 'SaveEveryNSteps' in train:
                        self.set_val(self.w_save_every, train['SaveEveryNSteps'])
                    if 'EmaSpan' in train:
                        self.set_val(self.w_ema_span, train['EmaSpan'])
                    
                    # Load Epoch Settings
                    for es in train.get('EpochSettings', []):
                        self.add_epoch_row(es)
                    
                    self.status_label.config(text="Loaded from config.json", foreground="green")
                    return
                    
                except Exception as e:
                    # If loading fails, just use defaults
                    self.status_label.config(text=f"Could not load config: {str(e)}", foreground="orange")
        
        # Fallback to simple defaults if config not found
        self.w_log_level.set("full")
    
    def set_val(self, widget, value):
        """Helper to set widget value"""
        if isinstance(widget, ttk.Entry) or isinstance(widget, ttk.Spinbox) or isinstance(widget, ttk.Combobox):
            widget.delete(0, tk.END)
            widget.insert(0, str(value))
    
    def get_float(self, widget):
        try:
            val = widget.get().strip()
            return float(val) if val else None
        except:
            return None
    
    def get_int(self, widget):
        try:
            val = widget.get().strip()
            return int(val) if val else None
        except:
            return None
    
    def apply_update(self):
        """Build and write the update JSON atomically"""
        try:
            # Build patch
            patch = {}
            
            # General
            general = {}
            if self.w_log_level.get().strip():
                general["LogLevel"] = self.w_log_level.get().strip()
            if general:
                patch["General"] = general
            
            # Training
            training = {}
            
            lr = self.get_float(self.w_lr)
            if lr is not None: training["LearningRate"] = lr
            
            wd = self.get_float(self.w_wd)
            if wd is not None: training["WeightDecay"] = wd
            
            dr = self.get_float(self.w_dropout)
            if dr is not None: training["Dropout"] = dr
            
            clip = self.get_float(self.w_clip)
            if clip is not None: training["GradientClipNorm"] = clip
            
            log_every = self.get_int(self.w_log_every)
            if log_every is not None: training["LogEveryNSteps"] = log_every
            
            save_every = self.get_int(self.w_save_every)
            if save_every is not None: training["SaveEveryNSteps"] = save_every
            
            ema_span = self.get_int(self.w_ema_span)
            if ema_span is not None: training["EmaSpan"] = ema_span
            
            # Epoch Settings
            epoch_settings_list = []
            for item in self.epoch_settings:
                es = {}
                
                epoch = self.get_int(item['epoch'])
                if epoch is not None:
                    es["Epoch"] = epoch
                
                lr_val = self.get_float(item['lr'])
                if lr_val is not None:
                    es["LearningRate"] = lr_val
                
                wd_val = self.get_float(item['wd'])
                if wd_val is not None:
                    es["WeightDecay"] = wd_val
                
                dr_val = self.get_float(item['dropout'])
                if dr_val is not None:
                    es["Dropout"] = dr_val
                
                if es:
                    epoch_settings_list.append(es)
            
            if epoch_settings_list:
                training["EpochSettings"] = epoch_settings_list
            
            if training:
                patch["Training"] = training
            
            # Check if there's anything to patch
            if not patch:
                messagebox.showwarning("Empty Patch", "No parameters specified. Nothing to update.")
                return
            
            # Build final JSON
            update_data = {
                "version": self.get_int(self.w_version) or 1,
                "apply_at": self.w_apply_at.get(),
                "patch": patch
            }
            
            # Atomic write: tmp -> rename
            if not self.run_dir or not os.path.isdir(self.run_dir):
                messagebox.showerror("Error", "Run directory not set or invalid")
                return
            
            tmp_path = os.path.join(self.run_dir, "run.update.json.tmp")
            final_path = os.path.join(self.run_dir, "run.update.json")
            
            # Write to tmp
            with open(tmp_path, 'w') as f:
                json.dump(update_data, f, indent=2)
            
            # Atomic rename
            if os.path.exists(final_path):
                os.remove(final_path)
            os.rename(tmp_path, final_path)
            
            version = update_data["version"]
            self.status_label.config(text=f"Update queued (v{version})", foreground="green")
            messagebox.showinfo("Success", f"Update v{version} queued successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply update: {str(e)}")


class ConfigEditor(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("PascalGPT Trainer Knobs (Python)")
        self.geometry("600x800")
        
        # Data store
        self.config = {}
        self.epoch_settings_frames = []
        
        # UI Setup
        self.setup_ui()
        self.load_defaults()

    def setup_ui(self):
        # Toolbar
        toolbar = ttk.Frame(self, padding=5)
        toolbar.pack(fill=tk.X)
        
        ttk.Button(toolbar, text="Load Config", command=self.load_config_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="Save Config", command=self.save_config_file).pack(side=tk.LEFT, padx=5)
        
        # Main scrollable area
        container = ScrollableFrame(self)
        container.pack(fill=tk.BOTH, expand=True)
        self.main_frame = container.scrollable_frame
        
        # Sections
        self.create_general_section()
        self.create_embeddings_section()
        self.create_vocabulary_section()
        self.create_dataset_section()
        self.create_transformer_section()
        self.create_training_section()
        self.create_epoch_settings_section()

    def create_section(self, title):
        frame = ttk.LabelFrame(self.main_frame, text=title, padding=10)
        frame.pack(fill=tk.X, padx=10, pady=5)
        return frame

    def add_field(self, parent, label, widget_type="entry", **kwargs):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        
        ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
        
        var = kwargs.pop('var', None)
        if widget_type == "spinbox":
            widget = ttk.Spinbox(row, **kwargs)
        elif widget_type == "combobox":
            widget = ttk.Combobox(row, **kwargs)
        else:
            widget = ttk.Entry(row, **kwargs)
            
        widget.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        if var:
            pass
            
        return widget

    def create_general_section(self):
        f = self.create_section("General")
        self.w_log_level = self.add_field(f, "LogLevel", "combobox", values=["full", "normal", "none"])

    def create_embeddings_section(self):
        f = self.create_section("Embeddings")
        self.w_vocab_size = self.add_field(f, "VocabSize", "spinbox", from_=100, to=200000)
        self.w_embed_dim = self.add_field(f, "EmbedDim", "spinbox", from_=8, to=4096)
        self.w_max_seq_len = self.add_field(f, "MaxSeqLength", "spinbox", from_=8, to=4096)
        self.w_activation = self.add_field(f, "Activation", "combobox", 
            values=["actGELU", "actReLU", "actSiLU", "actLeakyReLU", "actELU", "actSELU"])
        self.w_broadcast_axis = self.add_field(f, "BroadcastAxis", "combobox", values=["baRow", "baColumn"])

    def create_vocabulary_section(self):
        f = self.create_section("Vocabulary")
        self.w_min_freq = self.add_field(f, "MinFrequency", "spinbox", from_=1, to=100)

    def create_dataset_section(self):
        f = self.create_section("Dataset")
        self.w_seq_mode = self.add_field(f, "Sequence Mode", "combobox", values=["Chunk", "Full"], state="readonly")
        self.w_seq_mode.bind("<<ComboboxSelected>>", self._on_seq_mode_change)
        
        self.w_chunk_len = self.add_field(f, "Chunk Length", "spinbox", from_=1, to=4096)
        self.w_chunk_stride = self.add_field(f, "Chunk Stride", "spinbox", from_=1, to=4096)

    def _on_seq_mode_change(self, event):
        state = "normal" if self.w_seq_mode.get() == "Chunk" else "disabled"
        self.w_chunk_len.config(state=state)
        self.w_chunk_stride.config(state=state)

    def create_transformer_section(self):
        f = self.create_section("Transformer")
        self.w_trans_embed_dim = self.add_field(f, "Embed Dim", "spinbox", from_=8, to=4096)
        self.w_num_heads = self.add_field(f, "Num Heads", "spinbox", from_=1, to=128)
        self.w_hidden_dim = self.add_field(f, "Hidden Dim", "spinbox", from_=8, to=16384)
        self.w_trans_max_seq = self.add_field(f, "Max Seq Length", "spinbox", from_=8, to=4096)
        self.w_num_layers = self.add_field(f, "Num Layers", "spinbox", from_=1, to=96)
        self.w_use_rope = self.add_field(f, "Use RoPE", "combobox", values=["true", "false"])
        self.w_use_ape = self.add_field(f, "Use APE", "combobox", values=["true", "false"])

    def create_training_section(self):
        f = self.create_section("Training")
        self.w_epochs = self.add_field(f, "Epochs", "spinbox", from_=1, to=100)
        self.w_batch_size = self.add_field(f, "Batch Size", "spinbox", from_=1, to=1024)
        self.w_lr = self.add_field(f, "Learning Rate", "entry")
        self.w_wd = self.add_field(f, "WeightDecay", "entry")
        self.w_dropout = self.add_field(f, "Dropout", "spinbox", from_=0, to=0.9, increment=0.01)
        self.w_clip = self.add_field(f, "Grad ClipNorm", "spinbox", from_=0, to=10, increment=0.1)
        self.w_val_split = self.add_field(f, "Validation Split", "spinbox", from_=0, to=0.5, increment=0.01)
        self.w_log_every = self.add_field(f, "Log Every N", "spinbox", from_=1, to=1000)
        self.w_save_every = self.add_field(f, "Save Every N", "spinbox", from_=0, to=100000)
        self.w_ema_span = self.add_field(f, "EMA Span", "spinbox", from_=1, to=100)
        
        # Early Stopping Section
        es_frame = ttk.LabelFrame(f, text="Early Stopping", padding=5)
        es_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.w_es_enabled = self.add_field(es_frame, "Enabled", "combobox", values=["true", "false"], state="readonly")
        self.w_es_monitor = self.add_field(es_frame, "Monitor", "combobox", values=["val_loss", "val_ppl"], state="readonly")
        self.w_es_min_delta = self.add_field(es_frame, "Min Delta", "spinbox", from_=0.0001, to=1.0, increment=0.001)
        self.w_es_patience = self.add_field(es_frame, "Patience (epochs)", "spinbox", from_=1, to=20)
        self.w_es_min_epochs = self.add_field(es_frame, "Min Epochs", "spinbox", from_=1, to=50)
        self.w_es_restore_best = self.add_field(es_frame, "Restore Best Weights", "combobox", values=["true", "false"], state="readonly")

    def create_epoch_settings_section(self):
        self.epoch_frame = self.create_section("Per-Epoch Settings")
        self.epoch_container = ttk.Frame(self.epoch_frame)
        self.epoch_container.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(self.epoch_frame, text="+ Add Epoch Setting", command=self.add_epoch_row).pack(pady=5)

    def add_epoch_row(self, data=None):
        row_idx = len(self.epoch_settings_frames)
        frame = ttk.Frame(self.epoch_container, borderwidth=1, relief="solid", padding=5)
        frame.pack(fill=tk.X, pady=2)
        
        # Header
        h = ttk.Frame(frame)
        h.pack(fill=tk.X)
        ttk.Label(h, text=f"Setting #{row_idx+1}", font=("", 8, "bold")).pack(side=tk.LEFT)
        btn = ttk.Button(h, text="Remove", command=lambda f=frame: self.remove_epoch_row(f), width=8)
        btn.pack(side=tk.RIGHT)
        
        # Fields
        f_ep = self.add_field(frame, "Epoch", "spinbox", from_=1, to=100)
        f_lr = self.add_field(frame, "LearningRate", "entry")
        f_wd = self.add_field(frame, "WeightDecay", "entry")
        f_dr = self.add_field(frame, "Dropout", "spinbox", from_=0, to=0.9, increment=0.01)
        
        if data:
            f_ep.set(data.get('Epoch', 1))
            f_lr.insert(0, str(data.get('LearningRate', '')))
            f_wd.insert(0, str(data.get('WeightDecay', '')))
            f_dr.set(data.get('Dropout', ''))
        else:
            f_ep.set(row_idx + 1)
            
        self.epoch_settings_frames.append({
            'frame': frame,
            'epoch': f_ep, 'lr': f_lr, 'wd': f_wd, 'dropout': f_dr
        })

    def remove_epoch_row(self, frame_widget):
        frame_widget.destroy()
        self.epoch_settings_frames = [x for x in self.epoch_settings_frames if x['frame'].winfo_exists()]

    def load_defaults(self):
        self.set_val(self.w_log_level, "full")
        self.set_val(self.w_vocab_size, 10000)
        self.set_val(self.w_embed_dim, 256)
        self.set_val(self.w_max_seq_len, 256)
        self.set_val(self.w_activation, "actGELU")
        self.set_val(self.w_broadcast_axis, "baRow")
        self.set_val(self.w_min_freq, 2)
        self.set_val(self.w_seq_mode, "Chunk")
        self.set_val(self.w_chunk_len, 256)
        self.set_val(self.w_chunk_stride, 256)
        self.set_val(self.w_trans_embed_dim, 256)
        self.set_val(self.w_num_heads, 8)
        self.set_val(self.w_hidden_dim, 512)
        self.set_val(self.w_trans_max_seq, 512)
        self.set_val(self.w_num_layers, 6)
        self.set_val(self.w_use_rope, "true")
        self.set_val(self.w_use_ape, "false")
        self.set_val(self.w_epochs, 10)
        self.set_val(self.w_batch_size, 8)
        self.set_val(self.w_lr, 0.0015)
        self.set_val(self.w_wd, 0.001)
        self.set_val(self.w_dropout, 0.1)
        self.set_val(self.w_clip, 1.0)
        self.set_val(self.w_val_split, 0.1)
        self.set_val(self.w_log_every, 10)
        self.set_val(self.w_save_every, 100)
        self.set_val(self.w_ema_span, 20)
        # Early Stopping defaults
        self.set_val(self.w_es_enabled, "false")
        self.set_val(self.w_es_monitor, "val_loss")
        self.set_val(self.w_es_min_delta, 0.01)
        self.set_val(self.w_es_patience, 2)
        self.set_val(self.w_es_min_epochs, 2)
        self.set_val(self.w_es_restore_best, "true")
        self._on_seq_mode_change(None)

    def set_val(self, widget, value):
        if isinstance(widget, ttk.Entry) or isinstance(widget, ttk.Spinbox) or isinstance(widget, ttk.Combobox):
            widget.delete(0, tk.END)
            widget.insert(0, str(value))

    def load_config_file(self):
        filename = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if not filename: return
        
        try:
            with open(filename, 'r') as f:
                cfg = json.load(f)
            
            # Map JSON to Fields
            self.set_val(self.w_log_level, cfg.get('General', {}).get('LogLevel', 'full'))
            
            emb = cfg.get('Embeddings', {})
            self.set_val(self.w_vocab_size, emb.get('VocabSize', 10000))
            self.set_val(self.w_embed_dim, emb.get('EmbedDim', 256))
            self.set_val(self.w_max_seq_len, emb.get('MaxSeqLength', 256))
            self.set_val(self.w_activation, emb.get('Activation', 'actGELU'))
            self.set_val(self.w_broadcast_axis, emb.get('BroadcastAxis', 'baRow'))
            
            self.set_val(self.w_min_freq, cfg.get('Vocabulary', {}).get('MinFrequency', 2))
            
            ds = cfg.get('Dataset', {})
            self.set_val(self.w_seq_mode, ds.get('SequenceMode', 'Chunk'))
            self.set_val(self.w_chunk_len, ds.get('ChunkLen', 256))
            self.set_val(self.w_chunk_stride, ds.get('ChunkStride', 256))
            self._on_seq_mode_change(None)
            
            trans = cfg.get('Transformer', {})
            self.set_val(self.w_trans_embed_dim, trans.get('EmbedDim', 256))
            self.set_val(self.w_num_heads, trans.get('NumHeads', 8))
            self.set_val(self.w_hidden_dim, trans.get('HiddenDim', 512))
            self.set_val(self.w_trans_max_seq, trans.get('MaxSeqLength', 512))
            self.set_val(self.w_num_layers, trans.get('NumLayers', 6))
            self.set_val(self.w_use_rope, str(trans.get('UseRoPE', True)).lower())
            self.set_val(self.w_use_ape, str(trans.get('UseAbsolutePositionalEncoding', False)).lower())
            
            train = cfg.get('Training', {})
            self.set_val(self.w_epochs, train.get('Epochs', 10))
            self.set_val(self.w_batch_size, train.get('BatchSize', 8))
            self.set_val(self.w_lr, train.get('LearningRate', 0.0015))
            self.set_val(self.w_wd, train.get('WeightDecay', 0.001))
            self.set_val(self.w_dropout, train.get('Dropout', 0.1))
            self.set_val(self.w_clip, train.get('GradientClipNorm', 1.0))
            self.set_val(self.w_val_split, train.get('ValidationSplit', 0.1))
            self.set_val(self.w_log_every, train.get('LogEveryNSteps', 10))
            self.set_val(self.w_save_every, train.get('SaveEveryNSteps', 100))
            self.set_val(self.w_ema_span, train.get('EmaSpan', 20))
            
            # Early Stopping
            es = train.get('EarlyStopping', {})
            self.set_val(self.w_es_enabled, str(es.get('Enabled', False)).lower())
            self.set_val(self.w_es_monitor, es.get('Monitor', 'val_loss'))
            self.set_val(self.w_es_min_delta, es.get('MinDelta', 0.01))
            self.set_val(self.w_es_patience, es.get('Patience', 2))
            self.set_val(self.w_es_min_epochs, es.get('MinEpochs', 2))
            self.set_val(self.w_es_restore_best, str(es.get('RestoreBestWeights', True)).lower())
            
            for x in self.epoch_settings_frames: x['frame'].destroy()
            self.epoch_settings_frames = []
            
            for es in train.get('EpochSettings', []):
                self.add_epoch_row(es)
                
            messagebox.showinfo("Loaded", f"Loaded config from {os.path.basename(filename)}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load config: {str(e)}")

    def get_num(self, widget, type_func=int):
        try:
            return type_func(widget.get())
        except:
            return 0

    def save_config_file(self):
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            initialfile="config.json"
        )
        if not filename: return
        
        try:
            cfg = {
                "General": {
                    "LogLevel": self.w_log_level.get()
                },
                "Embeddings": {
                    "VocabSize": self.get_num(self.w_vocab_size),
                    "EmbedDim": self.get_num(self.w_embed_dim),
                    "MaxSeqLength": self.get_num(self.w_max_seq_len),
                    "Activation": self.w_activation.get(),
                    "BroadcastAxis": self.w_broadcast_axis.get()
                },
                "Vocabulary": {
                    "MinFrequency": self.get_num(self.w_min_freq)
                },
                "Dataset": {
                    "SequenceMode": self.w_seq_mode.get(),
                    "ChunkLen": self.get_num(self.w_chunk_len),
                    "ChunkStride": self.get_num(self.w_chunk_stride)
                },
                "Transformer": {
                    "EmbedDim": self.get_num(self.w_trans_embed_dim),
                    "NumHeads": self.get_num(self.w_num_heads),
                    "HiddenDim": self.get_num(self.w_hidden_dim),
                    "MaxSeqLength": self.get_num(self.w_trans_max_seq),
                    "NumLayers": self.get_num(self.w_num_layers),
                    "UseRoPE": self.w_use_rope.get() == "true",
                    "UseAbsolutePositionalEncoding": self.w_use_ape.get() == "true",
                },
                "Training": {
                    "Epochs": self.get_num(self.w_epochs),
                    "BatchSize": self.get_num(self.w_batch_size),
                    "LearningRate": self.get_num(self.w_lr, float),
                    "WeightDecay": self.get_num(self.w_wd, float),
                    "Dropout": self.get_num(self.w_dropout, float),
                    "GradientClipNorm": self.get_num(self.w_clip, float),
                    "ValidationSplit": self.get_num(self.w_val_split, float),
                    "LogEveryNSteps": self.get_num(self.w_log_every),
                    "SaveEveryNSteps": self.get_num(self.w_save_every),
                    "EmaSpan": self.get_num(self.w_ema_span),
                    "EarlyStopping": {
                        "Enabled": self.w_es_enabled.get() == "true",
                        "Monitor": self.w_es_monitor.get(),
                        "Mode": "min",  # Always min for now
                        "MinDelta": self.get_num(self.w_es_min_delta, float),
                        "Patience": self.get_num(self.w_es_patience),
                        "MinEpochs": self.get_num(self.w_es_min_epochs),
                        "RestoreBestWeights": self.w_es_restore_best.get() == "true"
                    },
                    "EpochSettings": []
                }
            }
            
            # Epoch Settings
            for item in self.epoch_settings_frames:
                es = {"Epoch": self.get_num(item['epoch'])}
                
                lr_val = item['lr'].get().strip()
                if lr_val: es["LearningRate"] = float(lr_val)
                
                wd_val = item['wd'].get().strip()
                if wd_val: es["WeightDecay"] = float(wd_val)
                
                dr_val = item['dropout'].get().strip()
                if dr_val: es["Dropout"] = float(dr_val)
                
                cfg["Training"]["EpochSettings"].append(es)
            
            with open(filename, 'w') as f:
                json.dump(cfg, f, indent=2)
                
            messagebox.showinfo("Saved", "Configuration saved successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save config: {str(e)}")


class TrainingViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("PascalGPT Training Console")
        self.root.geometry("1400x900")
        
        # Data storage
        self.meta = {}
        self.steps = []
        self.epochs = []
        self.training_end = None
        self.current_file = None
        self.run_dir = None
        self.auto_refresh = tk.BooleanVar(value=True)
        self.auto_refresh_interval = 2000
        self.last_update_time = None
        self.refresh_timer_id = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Top toolbar
        toolbar = ttk.Frame(self.root, padding="5")
        toolbar.pack(side=tk.TOP, fill=tk.X)
        
        ttk.Button(toolbar, text="Open Log File", command=self.open_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="Model Settings", command=self.open_settings).pack(side=tk.LEFT, padx=5)
        
        # Control buttons (NEW)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        self.stop_btn = ttk.Button(toolbar, text="STOP!", command=self.request_stop, 
                                    style="Danger.TButton")
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.update_btn = ttk.Button(toolbar, text="Dynamic Update", command=self.open_dynamic_update)
        self.update_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        ttk.Button(toolbar, text="Refresh", command=self.refresh_data).pack(side=tk.LEFT, padx=5)
        
        # Auto-refresh
        refresh_frame = ttk.Frame(toolbar)
        refresh_frame.pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(refresh_frame, text="Auto-refresh", variable=self.auto_refresh, 
                       command=self.toggle_auto_refresh).pack(side=tk.LEFT)
        ttk.Label(refresh_frame, text=f"({self.auto_refresh_interval/1000:.0f}s)", 
                 foreground="gray", font=("", 8)).pack(side=tk.LEFT, padx=2)
        
        self.file_label = ttk.Label(toolbar, text="No file loaded", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=20)
        
        # Status label
        self.status_label = ttk.Label(toolbar, text="", foreground="blue", font=("", 9, "bold"))
        self.status_label.pack(side=tk.RIGHT, padx=10)
        
        # Main container - use PanedWindow for resizable panels
        main_container = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel: Metadata
        left_panel = ttk.LabelFrame(main_container, text="Training Details", padding="10")
        main_container.add(left_panel, weight=1)
        
        self.meta_text = tk.Text(left_panel, width=35, height=20, wrap=tk.WORD, 
                                font=("Consolas", 9), state=tk.DISABLED)
        self.meta_text.pack(fill=tk.BOTH, expand=True)
        
        # Epoch summary table
        epoch_frame = ttk.LabelFrame(main_container, text="Epoch Summary", padding="10")
        main_container.add(epoch_frame, weight=1)
        
        columns = ("Epoch", "Train Loss", "Val Loss", "Train PPL", "Val PPL", "Tok/s", "Duration")
        self.epoch_tree = ttk.Treeview(epoch_frame, columns=columns, show="headings", height=8)
        
        col_widths = {"Epoch": 60, "Train Loss": 85, "Val Loss": 85, "Train PPL": 80, 
                      "Val PPL": 80, "Tok/s": 70, "Duration": 80}
        for col in columns:
            self.epoch_tree.heading(col, text=col)
            self.epoch_tree.column(col, width=col_widths.get(col, 80), anchor=tk.CENTER)
        
        scrollbar = ttk.Scrollbar(epoch_frame, orient=tk.VERTICAL, command=self.epoch_tree.yview)
        self.epoch_tree.configure(yscrollcommand=scrollbar.set)
        
        self.epoch_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Right panel
        right_panel = ttk.Frame(main_container)
        main_container.add(right_panel, weight=3)
        
        # Dataset title
        self.dataset_title = ttk.Label(right_panel, text="", 
                                      font=("Arial", 18, "bold"), 
                                      foreground="#2c3e50")
        self.dataset_title.pack(side=tk.TOP, pady=(0, 5))
        
        # Progress bar
        progress_frame = ttk.Frame(right_panel)
        progress_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))
        
        self.progress_label = ttk.Label(progress_frame, text="", font=("", 9))
        self.progress_label.pack(side=tk.TOP, anchor=tk.W)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate', length=400)
        self.progress_bar.pack(side=tk.TOP, fill=tk.X)
        
        # Matplotlib figure
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.ax_loss = self.fig.add_subplot(3, 1, 1)
        self.ax_grad = self.fig.add_subplot(3, 1, 2)
        self.ax_time = self.fig.add_subplot(3, 1, 3)
        
        self.fig.tight_layout(pad=3.0)
        
        # Status bar
        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Setup custom button style
        style = ttk.Style()
        style.configure("Danger.TButton", foreground="red", font=("", 9, "bold"))
    
    def request_stop(self):
        """Create run.stop file to request cooperative shutdown"""
        if not self.run_dir or not os.path.isdir(self.run_dir):
            messagebox.showwarning("No Run Directory", 
                "Please open a log file first to identify the run directory")
            return
        
        try:
            stop_file = os.path.join(self.run_dir, "run.stop")
            
            # Create empty file
            with open(stop_file, 'w') as f:
                pass
            
            self.status_label.config(text="Stop requested", foreground="orange")
            messagebox.showinfo("Stop Requested", 
                "Stop signal sent. Training will stop cooperatively at the next safe point.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create stop file: {str(e)}")
    
    def open_dynamic_update(self):
        """Open dynamic parameter update editor"""
        if not self.run_dir or not os.path.isdir(self.run_dir):
            messagebox.showwarning("No Run Directory", 
                "Please open a log file first to identify the run directory")
            return
        
        DynamicUpdateEditor(self.root, self.run_dir)
    
    def open_file(self):
        filename = filedialog.askopenfilename(
            title="Select Training Log File",
            filetypes=[("JSONL files", "*.jsonl"), ("All files", "*.*")]
        )
        
        if filename:
            self.current_file = filename
            
            # Determine run directory (same directory as log file)
            self.run_dir = os.path.dirname(filename)
            
            self.file_label.config(text=os.path.basename(filename), foreground="black")
            self.refresh_data()
            
            if self.auto_refresh.get():
                self.start_auto_refresh()
    
    def open_settings(self):
        ConfigEditor(self.root)
    
    def refresh_data(self):
        if not self.current_file:
            messagebox.showwarning("No File", "Please open a log file first")
            return
        
        try:
            self.load_data()
            self.update_metadata()
            self.update_epoch_table()
            self.update_graphs()
            self.update_progress()
            self.update_status()
            
            self.last_update_time = datetime.now()
            self.status_bar.config(text=f"Last updated: {self.last_update_time.strftime('%H:%M:%S')}")
            
            if self.training_end and self.auto_refresh.get():
                self.auto_refresh.set(False)
                self.stop_auto_refresh()
                messagebox.showinfo("Training Complete", 
                                   "Training has completed. Auto-refresh has been disabled.")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
            self.status_bar.config(text=f"Error: {str(e)}")
    
    def load_data(self):
        self.meta = {}
        self.steps = []
        self.epochs = []
        self.training_end = None
        
        # Open with explicit sharing mode to allow reading while Pascal is writing
        # Use 'rb' mode and decode manually to avoid buffering issues
        try:
            with open(self.current_file, 'r', encoding='utf-8', buffering=1) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                        
                    try:
                        # Fix invalid JSON values from Pascal output
                        clean_line = line.replace(':NAN,', ':null,').replace(':NAN}', ':null}')
                        clean_line = clean_line.replace(':INF,', ':null,').replace(':INF}', ':null}')
                        
                        data = json.loads(clean_line)
                        
                        if data.get('type') == 'meta':
                            self.meta = data
                        elif data.get('type') == 'step':
                            self.steps.append(data)
                        elif data.get('type') == 'epoch_end':
                            self.epochs.append(data)
                        elif data.get('type') == 'training_end':
                            self.training_end = data
                    except json.JSONDecodeError:
                        continue
        except (PermissionError, OSError):
            # Race condition with Pascal writing to the file
            # Just ignore this update cycle and try again next time
            return
        except Exception as e:
            print(f"[ERROR] Failed to read log file: {e}")
            raise
    
    def update_status(self):
        if not self.meta:
            self.status_label.config(text="")
            self.dataset_title.config(text="")
            return
        
        dataset_name = self.meta.get('dataset', 'Unknown Dataset')
        self.dataset_title.config(text=dataset_name)
        
        current_time = datetime.now().strftime('%H:%M')
        
       # if self.training_end:
       #     if self.training_end.get('interrupted', False):
       #         status_text = f"Interrupted ({current_time})"
       #         self.status_label.config(foreground="orange")
       #     else:
       #         status_text = f"Completed ({current_time})"
       #         self.status_label.config(foreground="green")
       # else:
       #     status_text = f"In Progress ({current_time})"
       #     self.status_label.config(foreground="black")
        
       # self.status_label.config(text=status_text)
        pass  # Placeholder to avoid empty function body
    
    def update_progress(self):
        if not self.steps or not self.meta:
            self.progress_bar['value'] = 0
            self.progress_label.config(text="")
            return
        
        total_epochs = self.meta.get('epochs', 0)
        if total_epochs == 0:
            self.progress_bar['value'] = 0
            self.progress_label.config(text="")
            return
        
        last_step = self.steps[-1]
        current_epoch = last_step['epoch']
        current_step = last_step['step']
        total_steps_per_epoch = last_step['total_steps']
        
        # Extended info for the progress label
        loss = last_step.get('batch_loss', 0.0)
        ema = last_step.get('ema', 0.0)
        
        # Handle both old and new formats
        # NEW format: has throughput_total and throughput_effective
        # OLD format: only has tokens_per_sec
        if 'throughput_total' in last_step:
            tks = last_step.get('throughput_total', 0.0)
            throughput_eff = last_step.get('throughput_effective', 0.0)
            eff = (throughput_eff / tks * 100) if tks > 0 else 0.0
        else:
            # Old format - use tokens_per_sec, no efficiency data
            tks = last_step.get('tokens_per_sec', 0.0)
            eff = 0.0  # Not available in old format

        completed_epochs = current_epoch - 1
        total_training_steps = total_epochs * total_steps_per_epoch
        current_training_step = (completed_epochs * total_steps_per_epoch) + current_step
        
        progress_pct = (current_training_step / total_training_steps) * 100
        self.progress_bar['value'] = progress_pct
        
        # Match CLI format: Step 21/161 | Loss: 8.3369 | EMA: 9.0273 | 1406 tk/s [Eff: 50.5%]
        if eff > 0:
            status_text = f"Step {current_step}/{total_steps_per_epoch} | Loss: {loss:.4f} | EMA: {ema:.4f} | {tks:.0f} tk/s [Eff: {eff:.1f}%]"
        else:
            # Old format - don't show efficiency
            status_text = f"Step {current_step}/{total_steps_per_epoch} | Loss: {loss:.4f} | EMA: {ema:.4f} | {tks:.0f} tk/s"
        
        self.progress_label.config(
            text=f"Epoch {current_epoch}/{total_epochs} • {status_text} • Overall: {progress_pct:.1f}%"
        )
    
    def calculate_elapsed_time(self):
        if not self.meta or 'timestamp' not in self.meta:
            return None
        
        try:
            start_time_str = self.meta['timestamp']
            start_time = datetime.fromisoformat(start_time_str)
            
            if self.training_end and 'timestamp' in self.training_end:
                end_time = datetime.fromisoformat(self.training_end['timestamp'])
            else:
                end_time = datetime.now()
            
            elapsed = end_time - start_time
            
            total_seconds = int(elapsed.total_seconds())
            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60
            
            return f"{hours}h {minutes}m {seconds}s"
        except:
            return None
    
    def update_metadata(self):
        self.meta_text.config(state=tk.NORMAL)
        self.meta_text.delete(1.0, tk.END)
        
        if self.meta:
            elapsed_str = self.calculate_elapsed_time()
            elapsed_label = "Total Duration" if self.training_end else "Elapsed Time"
            
            lines = [
                f"Dataset: {self.meta.get('dataset', 'N/A')}",
                f"Vocabulary Size: {self.meta.get('vocab_size', 'N/A'):,}",
                f"",
                f"Model Architecture:",
                f"  Embedding Dim: {self.meta.get('embed_dim', 'N/A')}",
                f"  Layers: {self.meta.get('num_layers', 'N/A')}",
                f"  Attention Heads: {self.meta.get('num_heads', 'N/A')}",
                f"  Max Seq Length: {self.meta.get('max_seq_len', 'N/A')}",
                f"",
                f"Training Parameters:",
                f"  Learning Rate: {self.meta.get('lr', 'N/A'):.6f}",
                f"  Weight Decay: {self.meta.get('weight_decay', 'N/A'):.6f}",
                f"  Dropout: {self.meta.get('dropout', 'N/A'):.2f}",
                f"  Batch Size: {self.meta.get('batch_size', 'N/A')}",
                f"  Epochs: {self.meta.get('epochs', 'N/A')}",
                f"  Grad Clip: {self.meta.get('grad_clip', 'N/A')}",
            ]
            
            # Early Stopping section
            early_stop = self.meta.get('early_stopping', {})
            if early_stop and early_stop.get('enabled', False):
                lines.extend([
                    f"",
                    f"Early Stopping:",
                    f"  Enabled: Yes",
                    f"  Monitor: {early_stop.get('monitor', 'N/A')}",
                    f"  Patience: {early_stop.get('patience', 'N/A')} epochs",
                    f"  Min Delta: {early_stop.get('min_delta', 0):.4f}",
                    f"  Min Epochs: {early_stop.get('min_epochs', 'N/A')}",
                    f"  Restore Best: {'Yes' if early_stop.get('restore_best', False) else 'No'}",
                ])
            else:
                lines.extend([
                    f"",
                    f"Early Stopping: Disabled",
                ])
            
            lines.extend([
                f"",
                f"Started: {self.meta.get('timestamp', 'N/A')}",
            ])
            
            if elapsed_str:
                lines.append(f"{elapsed_label}: {elapsed_str}")
            
            # Show stop reason if training has ended
            if self.training_end:
                reason = self.training_end.get('reason', 'unknown')
                reason_display = {
                    'normal': 'Completed normally',
                    'early_stopping': 'Early stopping triggered',
                    'interrupted': 'Interrupted by user'
                }.get(reason, reason)
                lines.extend([
                    f"",
                    f"Stop Reason: {reason_display}",
                ])
            
            self.meta_text.insert(1.0, "\n".join(lines))
        else:
            self.meta_text.insert(1.0, "No metadata available")
        
        self.meta_text.config(state=tk.DISABLED)
    
    def calculate_epoch_tokens_per_sec(self, epoch_num):
        """Calculate average tokens/sec for a given epoch from step data"""
        epoch_steps = [s for s in self.steps if s['epoch'] == epoch_num]
        if not epoch_steps:
            return 0.0
        
        # Use tokens_per_sec from log if available
        if 'tokens_per_sec' in epoch_steps[0]:
            valid_tps = [s['tokens_per_sec'] for s in epoch_steps if s.get('tokens_per_sec', 0) > 0]
            if valid_tps:
                return sum(valid_tps) / len(valid_tps)
        
        # Fallback: calculate from tokens and time_ms
        total_tokens = sum(s.get('tokens', 0) for s in epoch_steps)
        total_time_ms = sum(s.get('time_ms', 0) for s in epoch_steps)
        
        if total_time_ms > 0:
            return total_tokens / (total_time_ms / 1000.0)
        return 0.0
    
    def update_epoch_table(self):
        for item in self.epoch_tree.get_children():
            self.epoch_tree.delete(item)
        
        for epoch in self.epochs:
            epoch_num = epoch.get('epoch', 0)
            avg_tps = self.calculate_epoch_tokens_per_sec(epoch_num)
            
            values = (
                epoch_num,
                f"{epoch.get('train_loss', 0):.4f}",
                f"{epoch.get('val_loss', 0):.4f}",
                f"{epoch.get('train_ppl', 0):.2f}",
                f"{epoch.get('val_ppl', 0):.2f}",
                f"{avg_tps:.0f}" if avg_tps > 0 else "—",
                f"{epoch.get('duration_sec', 0):.1f}s"
            )
            self.epoch_tree.insert("", tk.END, values=values)
        
        if self.steps:
            last_step = self.steps[-1]
            current_epoch = last_step['epoch']
            
            completed_epochs = [e['epoch'] for e in self.epochs]
            
            if current_epoch not in completed_epochs:
                epoch_steps = [s for s in self.steps if s['epoch'] == current_epoch]
                
                if epoch_steps:
                    avg_train_loss = sum(s['avg_loss'] for s in epoch_steps) / len(epoch_steps)
                    train_ppl = 2.71828 ** avg_train_loss
                    avg_tps = self.calculate_epoch_tokens_per_sec(current_epoch)
                    
                    values = (
                        f"{current_epoch}*",
                        f"{avg_train_loss:.4f}",
                        "—",
                        f"{train_ppl:.2f}",
                        "—",
                        f"{avg_tps:.0f}" if avg_tps > 0 else "—",
                        "In progress"
                    )
                    item_id = self.epoch_tree.insert("", tk.END, values=values)
                    self.epoch_tree.item(item_id, tags=('inprogress',))
                    self.epoch_tree.tag_configure('inprogress', background='#ffffcc')
    
    def calculate_global_ema(self, alpha=0.095):
        if not self.steps:
            return [], []
        
        step_nums = []
        ema_values = []
        ema = None
        use_log_ema = 'ema_global' in self.steps[0]
        
        for s in self.steps:
            step_num = s['step'] + (s['epoch'] - 1) * s['total_steps']
            step_nums.append(step_num)
            
            if use_log_ema:
                ema_values.append(s['ema_global'])
            else:
                batch_loss = s['batch_loss']
                if ema is None:
                    ema = batch_loss
                else:
                    ema = alpha * batch_loss + (1.0 - alpha) * ema
                ema_values.append(ema)
        
        return step_nums, ema_values
    
    def update_graphs(self):
        if not self.steps:
            return
        
        self.ax_loss.clear()
        self.ax_grad.clear()
        self.ax_time.clear()
        
        global_step_nums, global_ema = self.calculate_global_ema()
        
        step_nums = []
        batch_loss = []
        avg_loss_epoch = []
        ema_epoch = []
        grad_norms = []
        grad_norms_preclip = []
        times = []
        
        last_epoch = None
        for s in self.steps:
            current_epoch = s['epoch']
            
            if last_epoch is not None and current_epoch != last_epoch:
                step_nums.append(step_nums[-1] + 0.5)
                batch_loss.append(float('nan'))
                avg_loss_epoch.append(float('nan'))
                ema_epoch.append(float('nan'))
                grad_norms.append(float('nan'))
                grad_norms_preclip.append(float('nan'))
                times.append(float('nan'))
            
            step_nums.append(s['step'] + (s['epoch'] - 1) * s['total_steps'])
            batch_loss.append(s['batch_loss'])
            avg_loss_epoch.append(s['avg_loss'])
            ema_epoch.append(s['ema'])
            grad_norms.append(s['grad_norm'])
            grad_norms_preclip.append(s.get('grad_norm_preclip', s['grad_norm']))
            times.append(s['time_ms'])
            
            last_epoch = current_epoch
        
        # Plot 1: Loss
        self.ax_loss.plot(step_nums, batch_loss, 'o', label='Batch Loss', 
                         alpha=1, markersize=2, color='gray')
        self.ax_loss.plot(step_nums, avg_loss_epoch, '-', label='Avg (per epoch)', 
                         linewidth=1.5, alpha=0.7, color='#2ecc71')
        self.ax_loss.plot(step_nums, ema_epoch, '-', label='EMA (per epoch)', 
                         linewidth=1.5, alpha=0.8, color='#e74c3c')
        self.ax_loss.plot(global_step_nums, global_ema, '-', label='EMA (global)', 
                         linewidth=2.5, color='#3498db')
        
        for epoch in self.epochs:
            epoch_num = epoch['epoch']
            if epoch_num > 1:
                epoch_steps = [s for s in self.steps if s['epoch'] == epoch_num]
                if epoch_steps:
                    boundary_step = epoch_steps[0]['step'] + (epoch_num - 1) * epoch_steps[0]['total_steps']
                    self.ax_loss.axvline(x=boundary_step, color='darkblue', linestyle='--', 
                                        alpha=0.7, linewidth=1.5, label=f'Epoch {epoch_num}' if epoch_num == 2 else '')
                    y_pos = self.ax_loss.get_ylim()[1] * 0.95
                    self.ax_loss.text(boundary_step, y_pos, 
                                     f' E{epoch_num} ', ha='center', va='top', 
                                     fontsize=9, bbox=dict(boxstyle='round,pad=0.3', 
                                     facecolor='darkblue', alpha=0.3, edgecolor='darkblue'))
        
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.set_title('Training Loss Over Time')
        self.ax_loss.legend(loc='upper right')
        self.ax_loss.grid(True, alpha=0.3)
        
        # Plot 2: Gradient Norm
        self.ax_grad.plot(step_nums, grad_norms_preclip, '-', color='orange', linewidth=1.5, 
                         label='Pre-clip', alpha=0.7)
        self.ax_grad.plot(step_nums, grad_norms, '-', color='green', linewidth=1.5, 
                         label='Post-clip')
        
        for epoch in self.epochs:
            epoch_num = epoch['epoch']
            if epoch_num > 1:
                epoch_steps = [s for s in self.steps if s['epoch'] == epoch_num]
                if epoch_steps:
                    boundary_step = epoch_steps[0]['step'] + (epoch_num - 1) * epoch_steps[0]['total_steps']
                    self.ax_grad.axvline(x=boundary_step, color='darkblue', linestyle='--', 
                                        alpha=0.7, linewidth=1.5)
                    y_pos = self.ax_grad.get_ylim()[1] * 0.95
                    self.ax_grad.text(boundary_step, y_pos, 
                                     f' E{epoch_num} ', ha='center', va='top', 
                                     fontsize=9, bbox=dict(boxstyle='round,pad=0.3', 
                                     facecolor='darkblue', alpha=0.3, edgecolor='darkblue'))
        
        self.ax_grad.set_ylabel('Gradient Norm')
        self.ax_grad.set_title('Gradient Norm')
        self.ax_grad.legend(loc='upper right')
        self.ax_grad.grid(True, alpha=0.3)
        
        # Plot 3: Time per Step
        self.ax_time.plot(step_nums, times, '-', color='orange', linewidth=1.5)
        
        for epoch in self.epochs:
            epoch_num = epoch['epoch']
            if epoch_num > 1:
                epoch_steps = [s for s in self.steps if s['epoch'] == epoch_num]
                if epoch_steps:
                    boundary_step = epoch_steps[0]['step'] + (epoch_num - 1) * epoch_steps[0]['total_steps']
                    self.ax_time.axvline(x=boundary_step, color='darkblue', linestyle='--', 
                                        alpha=0.7, linewidth=1.5)
                    y_pos = self.ax_time.get_ylim()[1] * 0.95
                    self.ax_time.text(boundary_step, y_pos, 
                                     f' E{epoch_num} ', ha='center', va='top', 
                                     fontsize=9, bbox=dict(boxstyle='round,pad=0.3', 
                                     facecolor='darkblue', alpha=0.3, edgecolor='darkblue'))
        
        self.ax_time.set_xlabel('Training Step')
        self.ax_time.set_ylabel('Time (ms)')
        self.ax_time.set_title('Time per Step')
        self.ax_time.grid(True, alpha=0.3)
        
        self.fig.tight_layout(pad=3.0)
        self.canvas.draw()
    
    def toggle_auto_refresh(self):
        if self.auto_refresh.get():
            if self.current_file:
                self.start_auto_refresh()
        else:
            self.stop_auto_refresh()
    
    def start_auto_refresh(self):
        self.stop_auto_refresh()
        
        if not self.current_file:
            return
        
        self.refresh_timer_id = self.root.after(self.auto_refresh_interval, self.auto_refresh_callback)
        self.status_bar.config(text=f"Auto-refresh enabled (every {self.auto_refresh_interval/1000:.0f}s)")
    
    def auto_refresh_callback(self):
        if self.auto_refresh.get() and self.current_file:
            self.refresh_data()
            if self.auto_refresh.get():
                self.refresh_timer_id = self.root.after(self.auto_refresh_interval, self.auto_refresh_callback)
    
    def stop_auto_refresh(self):
        if self.refresh_timer_id:
            self.root.after_cancel(self.refresh_timer_id)
            self.refresh_timer_id = None
            self.status_bar.config(text="Auto-refresh disabled")
    
    def on_closing(self):
        self.stop_auto_refresh()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = TrainingViewer(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
