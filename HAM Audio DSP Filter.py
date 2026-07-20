import sys
import os
import wave
import datetime
import numpy as np
import pyqtgraph as pg
import sounddevice as sd
import scipy.signal as signal
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QComboBox, 
                             QCheckBox, QGroupBox, QSlider, QInputDialog, QLineEdit,
                             QSpinBox)
from PyQt6.QtCore import QTimer, Qt

class HamLoggerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Custom HAM Audio DSP Monitor & Visual Filter by 6K2LVH")
        self.resize(800, 750)

        # 녹음 폴더 설정
        if getattr(sys, 'frozen', False):
            # exe 파일로 빌드되어 실행될 때는 exe 파일이 있는 폴더를 기준으로 삼습니다.
            base_dir = os.path.dirname(sys.executable)
        else:
            # 일반 파이썬 스크립트로 실행될 때는 스크립트가 있는 폴더를 기준으로 삼습니다.
            base_dir = os.path.dirname(os.path.abspath(__file__))
            
        self.records_dir = os.path.join(base_dir, "Records")
        os.makedirs(self.records_dir, exist_ok=True)

        # 오디오 및 녹음 설정
        self.fs = 44100
        self.chunk_size = 4096 
        self.audio_data = np.zeros(self.chunk_size)
        self.stream = None
        self.volume_multiplier = 1.0
        self.is_recording = False
        self.wave_file = None
        self.current_recording_filepath = ""
        self.current_default_basename = "" 

        # DSP 필터 설정
        self.filter_enabled = False
        self.sos = None
        self.zi = None

        # FFT 설정
        self.window_func = np.hanning(self.chunk_size)
        self.fft_freqs = np.fft.rfftfreq(self.chunk_size, 1.0 / self.fs)
        self.baseline_fft = None
        self.current_raw_fft_db = np.zeros_like(self.fft_freqs)

        self.init_ui()
        self.update_filter_params() 
        self.change_audio_device()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # 1. 설정 그룹 (라우팅, 볼륨, 필터)
        audio_group = QGroupBox("오디오 라우팅 및 DSP 설정")
        audio_layout = QVBoxLayout()
        
        # 입출력 선택
        device_layout = QHBoxLayout()
        self.device_in_combo = QComboBox()
        self.device_out_combo = QComboBox()
        device_layout.addWidget(QLabel("입력:"))
        device_layout.addWidget(self.device_in_combo, stretch=1)
        device_layout.addWidget(QLabel("출력:"))
        device_layout.addWidget(self.device_out_combo, stretch=1)
        audio_layout.addLayout(device_layout)
        
        # 모니터링 및 볼륨
        control_layout = QHBoxLayout()
        self.monitor_checkbox = QCheckBox("모니터링")
        control_layout.addWidget(self.monitor_checkbox)
        control_layout.addWidget(QLabel("볼륨:"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 200)
        self.volume_slider.setValue(100)
        self.volume_slider.valueChanged.connect(self.update_volume)
        control_layout.addWidget(self.volume_slider)
        self.volume_label = QLabel("100%")
        control_layout.addWidget(self.volume_label)
        audio_layout.addLayout(control_layout)

        # --- 대역통과 필터(Bandpass Filter) UI ---
        filter_layout = QHBoxLayout()
        self.filter_checkbox = QCheckBox("필터 적용")
        self.filter_checkbox.stateChanged.connect(self.toggle_filter)
        filter_layout.addWidget(self.filter_checkbox)
        
        filter_layout.addWidget(QLabel("Low Cut (Hz):"))
        self.low_cut_spin = QSpinBox()
        self.low_cut_spin.setRange(20, 5000)
        self.low_cut_spin.setValue(300) 
        # 스핀박스 변경 시 양방향 동기화 함수 호출
        self.low_cut_spin.valueChanged.connect(self.on_spinbox_changed)
        filter_layout.addWidget(self.low_cut_spin)

        filter_layout.addWidget(QLabel("High Cut (Hz):"))
        self.high_cut_spin = QSpinBox()
        self.high_cut_spin.setRange(200, 15000)
        self.high_cut_spin.setValue(3000) 
        self.high_cut_spin.valueChanged.connect(self.on_spinbox_changed)
        filter_layout.addWidget(self.high_cut_spin)
        
        filter_layout.addStretch()
        audio_layout.addLayout(filter_layout)
        
        audio_group.setLayout(audio_layout)
        layout.addWidget(audio_group)

        # 2. 시각화 (스코프)
        pg.setConfigOption('background', (30, 30, 30))
        pg.setConfigOption('foreground', 'w')
        
        self.wave_widget = pg.PlotWidget(title="시간 파형 (Time Domain)")
        self.wave_widget.setYRange(-1.0, 1.0)
        self.wave_curve = self.wave_widget.plot(pen=pg.mkPen('g', width=1.0))
        layout.addWidget(self.wave_widget, stretch=1)

        self.fft_widget = pg.PlotWidget(title="주파수 스펙트럼 (0~4000Hz)")
        self.fft_widget.setLabel('bottom', '주파수 (Hz)')
        self.fft_widget.setLabel('left', '강도 (dB)')
        self.fft_widget.setXRange(0, 4000)
        self.fft_widget.setYRange(-80, 0)
        self.fft_curve = self.fft_widget.plot(pen=pg.mkPen('c', width=1.5), fillLevel=-80, brush=(0, 255, 255, 40))
        self.baseline_curve = self.fft_widget.plot(pen=pg.mkPen((150, 150, 150), width=1, style=Qt.PenStyle.DashLine))
        layout.addWidget(self.fft_widget, stretch=1)

        # === 필터 시각화 영역 (LinearRegionItem) 추가 ===
        # 초기값을 스핀박스와 동일하게 설정 (300Hz ~ 3000Hz)
        self.filter_region = pg.LinearRegionItem([300, 3000], bounds=[20, 15000])
        # 직관성을 높이기 위해 영역 색상을 반투명한 녹색으로 설정
        self.filter_region.setBrush(pg.mkBrush(0, 255, 0, 50))
        self.filter_region.setHoverBrush(pg.mkBrush(0, 255, 0, 80))
        self.filter_region.setZValue(10) # 그래프 선들보다 항상 위에 표시되도록 설정
        
        # 마우스로 드래그할 때 발생하는 시그널을 동기화 함수에 연결
        self.filter_region.sigRegionChanged.connect(self.on_region_changed)
        
        self.fft_widget.addItem(self.filter_region)
        self.filter_region.hide() # 처음에는 필터가 꺼져 있으므로 숨김

        # 3. 버튼들
        btn_layout = QHBoxLayout()
        self.record_btn = QPushButton("녹음 시작")
        self.record_btn.clicked.connect(self.toggle_recording)
        self.capture_btn = QPushButton("기준점 캡처")
        self.capture_btn.clicked.connect(self.capture_baseline)
        self.clear_base_btn = QPushButton("기준 초기화")
        self.clear_base_btn.clicked.connect(self.clear_baseline)
        self.relative_checkbox = QCheckBox("변화량(ΔdB) 보기")
        
        btn_layout.addWidget(self.record_btn)
        btn_layout.addWidget(self.capture_btn)
        btn_layout.addWidget(self.clear_base_btn)
        btn_layout.addWidget(self.relative_checkbox)
        layout.addLayout(btn_layout)

        # 장치 스캔 및 타이머
        self.setup_devices()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(50)

    # --- UI 양방향 동기화 및 필터 제어 로직 ---
    def on_region_changed(self):
        """마우스로 스펙트럼 위의 영역을 드래그할 때 실행됩니다."""
        min_f, max_f = self.filter_region.getRegion()
        
        # 무한 루프(시그널 핑퐁)를 막기 위해 잠시 스핀박스의 시그널을 차단합니다.
        self.low_cut_spin.blockSignals(True)
        self.high_cut_spin.blockSignals(True)
        
        self.low_cut_spin.setValue(int(min_f))
        self.high_cut_spin.setValue(int(max_f))
        
        self.low_cut_spin.blockSignals(False)
        self.high_cut_spin.blockSignals(False)
        
        self.update_filter_params()

    def on_spinbox_changed(self):
        """스핀박스의 숫자를 수동으로 변경할 때 실행됩니다."""
        low = self.low_cut_spin.value()
        high = self.high_cut_spin.value()
        
        if low >= high:
            low = high - 10
            self.low_cut_spin.setValue(low)

        # 영역 아이템의 시그널을 차단하고 위치를 이동시킵니다.
        self.filter_region.blockSignals(True)
        self.filter_region.setRegion([low, high])
        self.filter_region.blockSignals(False)
        
        self.update_filter_params()

    def update_filter_params(self):
        """실제 DSP 필터 계수(SOS)를 다시 계산합니다."""
        low = self.low_cut_spin.value()
        high = self.high_cut_spin.value()
        self.sos = signal.butter(4, [low, high], btype='bandpass', fs=self.fs, output='sos')
        self.zi = signal.sosfilt_zi(self.sos)

    def toggle_filter(self):
        """필터 체크박스 상태에 따라 영역 그래픽을 켜고 끕니다."""
        self.filter_enabled = self.filter_checkbox.isChecked()
        if self.filter_enabled:
            self.filter_region.show()
            if self.sos is not None:
                self.zi = signal.sosfilt_zi(self.sos) * 0
        else:
            self.filter_region.hide()

    # --- 디바이스 및 기능 로직 ---
    def setup_devices(self):
        self.input_devices, self.output_devices = [], []
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                self.input_devices.append(i); self.device_in_combo.addItem(dev['name'], i)
            if dev['max_output_channels'] > 0:
                self.output_devices.append(i); self.device_out_combo.addItem(dev['name'], i)
        self.device_in_combo.currentIndexChanged.connect(self.change_audio_device)
        self.device_out_combo.currentIndexChanged.connect(self.change_audio_device)

    def toggle_recording(self):
        if not self.is_recording:
            self.current_default_basename = f"QSO_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            filename = f"{self.current_default_basename}.wav"
            self.current_recording_filepath = os.path.join(self.records_dir, filename)
            
            self.wave_file = wave.open(self.current_recording_filepath, 'wb')
            self.wave_file.setnchannels(1); self.wave_file.setsampwidth(2); self.wave_file.setframerate(self.fs)
            self.is_recording = True
            self.record_btn.setText("녹음 중지"); self.record_btn.setStyleSheet("background-color: darkred; color: white;")
        else:
            self.is_recording = False
            if self.wave_file: self.wave_file.close()
            self.record_btn.setText("녹음 시작"); self.record_btn.setStyleSheet("")
            
            name, ok = QInputDialog.getText(
                self, "녹음 완료", "파일 이름:", QLineEdit.EchoMode.Normal, self.current_default_basename
            )
            if ok: 
                new_path = os.path.join(self.records_dir, f"{name.strip()}.wav")
                if new_path != self.current_recording_filepath:
                    os.rename(self.current_recording_filepath, new_path)

    def update_volume(self, value):
        self.volume_multiplier = value / 100.0
        self.volume_label.setText(f"{value}%")

    def audio_callback(self, indata, outdata, frames, time, status):
        raw_audio = indata[:, 0]
        
        if self.filter_enabled and self.sos is not None:
            processed_audio, self.zi = signal.sosfilt(self.sos, raw_audio, zi=self.zi)
        else:
            processed_audio = raw_audio

        self.audio_data = processed_audio

        if self.is_recording and self.wave_file:
            self.wave_file.writeframes((processed_audio * 32767).astype(np.int16).tobytes())
            
        if self.monitor_checkbox.isChecked():
            out_audio = processed_audio * self.volume_multiplier
            outdata[:, 0] = out_audio
            outdata[:, 1] = out_audio
        else: 
            outdata.fill(0)

    def change_audio_device(self):
        if self.stream: self.stream.stop(); self.stream.close()
        in_idx, out_idx = self.device_in_combo.currentIndex(), self.device_out_combo.currentIndex()
        if in_idx >= 0 and out_idx >= 0:
            self.stream = sd.Stream(device=(self.input_devices[in_idx], self.output_devices[out_idx]),
                                    channels=(1, 2), samplerate=self.fs, blocksize=self.chunk_size,
                                    callback=self.audio_callback)
            self.stream.start()

    def update_plot(self):
        self.wave_curve.setData(self.audio_data)
        windowed_data = self.audio_data * self.window_func
        fft_db = 20 * np.log10(np.abs(np.fft.rfft(windowed_data)) / (self.chunk_size / 2) + 1e-10)
        self.current_raw_fft_db = fft_db
        
        if self.baseline_fft is not None:
            self.baseline_curve.setData(self.fft_freqs, self.baseline_fft); self.baseline_curve.show()
        else: self.baseline_curve.hide()

        if self.relative_checkbox.isChecked() and self.baseline_fft is not None:
            self.fft_curve.setData(self.fft_freqs, fft_db - self.baseline_fft)
        else: self.fft_curve.setData(self.fft_freqs, fft_db)

    def capture_baseline(self): self.baseline_fft = self.current_raw_fft_db.copy()
    def clear_baseline(self): self.baseline_fft = None

    def closeEvent(self, event):
        self.is_recording = False
        if self.wave_file: self.wave_file.close()
        if self.stream: self.stream.stop(); self.stream.close()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = HamLoggerApp()
    window.show()
    sys.exit(app.exec())