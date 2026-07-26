import os
import json
import time
import wave
import queue
import threading
import numpy as np
import tkinter as tk
import pyaudio
import librosa
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class FFTProcessor:
	def __init__(self, sample_rate = 44100, chunk_size = 2048, noise_threshold = 500):
		self.sample_rate = sample_rate
		self.chunk_size = chunk_size
		self.noise_threshold = noise_threshold
		# precompute the Hann window once, reused every call to save cycles
		self.window = np.hanning(chunk_size)
		# precompute the frequency bins that correspond to each FFT index
		self.freqs = np.fft.rfftfreq(chunk_size, d = 1.0 / sample_rate)

	def process(self, samples):
		# samples is already a decoded int16 numpy array, passed in from VoiceRecorder
		if len(samples) != self.chunk_size:
			# pad or trim so windowing always lines up, in case the stream gives a short read
			samples = np.resize(samples, self.chunk_size)
		# apply the Hann window to reduce spectral leakage before FFT
		windowed = samples.astype(np.float64) * self.window
		# real FFT since audio is real-valued, this is half the cost of full FFT
		spectrum = np.fft.rfft(windowed)
		magnitude = np.abs(spectrum)
		# zero out anything below the noise floor so silence doesn't get treated as signal
		magnitude[magnitude < self.noise_threshold] = 0
		return magnitude, self.freqs

	def set_noise_threshold(self, value):
		self.noise_threshold = value

class FeatureExtractor:
	def __init__(self, sample_rate = 44100, n_mfcc = 13):
		self.sample_rate = sample_rate
		self.n_mfcc = n_mfcc

	def extract(self, samples, magnitude, freqs):
		total_energy = np.sum(magnitude)
		if total_energy == 0:
			# silence, return a zeroed feature vector instead of running MFCC on nothing
			return self._empty_features()

		# dominant frequency still comes from the FFT, kept for the GUI display
		dominant_idx = np.argmax(magnitude)
		dominant_freq = freqs[dominant_idx]

		# librosa expects float audio normalized to -1..1, not raw int16
		y = samples.astype(np.float32) / 32768.0

		mfcc = librosa.feature.mfcc(
			y = y,
			sr = self.sample_rate,
			n_mfcc = self.n_mfcc,
			n_fft = len(y),
			hop_length = len(y) + 1,
			center = False
		)
		# mfcc comes back shaped (n_mfcc, num_frames), we only have 1 frame here
		vector = mfcc[:, 0]

		return {
			'vector': vector,
			'dominant_freq': dominant_freq,
			'total_energy': total_energy
		}

	def _empty_features(self):
		return {
			'vector': np.zeros(self.n_mfcc),
			'dominant_freq': 0.0,
			'total_energy': 0.0
		}


class SimilarityStrategy:
	def compare(self, vector_a, vector_b):
		raise NotImplementedError


class EuclideanSimilarity(SimilarityStrategy):
	def compare(self, vector_a, vector_b):
		# normalize vectors first so loud/quiet versions of the same signal still match
		norm_a = self._normalize(vector_a)
		norm_b = self._normalize(vector_b)
		distance = np.linalg.norm(norm_a - norm_b)
		# convert distance into a 0-1 similarity score, closer to 1 means more similar
		similarity = 1.0 / (1.0 + distance)
		return similarity

	def _normalize(self, vector):
		norm = np.linalg.norm(vector)
		if norm == 0:
			return vector
		return vector / norm


class CosineSimilarity(SimilarityStrategy):
	def compare(self, vector_a, vector_b):
		norm_a = np.linalg.norm(vector_a)
		norm_b = np.linalg.norm(vector_b)
		if norm_a == 0 or norm_b == 0:
			return 0.0
		return np.dot(vector_a, vector_b) / (norm_a * norm_b)


class SignalDatabase:
	def __init__(self, filepath = 'signal_templates.json', feature_dim = 13):
		self.filepath = filepath
		self.feature_dim = feature_dim
		self.templates = {}  # label -> feature vector (as list)
		self.load()

	def load(self):
		if not os.path.exists(self.filepath):
			return
		if os.path.getsize(self.filepath) == 0:
			# empty file (e.g. left behind from a manual delete), treat same as missing
			return
		with open(self.filepath, 'r') as f:
			try:
				data = json.load(f)
			except json.JSONDecodeError:
				# corrupted or partially-written file, don't crash the app over it,
				# just start fresh, the next save() will overwrite it with valid JSON
				print(f'Warning: {self.filepath} was empty or corrupted, starting with an empty database.')
				return

		stored_dim = data.get('feature_dim', None)
		raw_templates = data.get('templates', {})

		if stored_dim == self.feature_dim:
			# database was built with the same feature extractor, safe to load as-is
			self.templates = raw_templates
		else:
			# legacy database from an older feature extractor (different vector length),
			# keep only templates whose vector actually matches the current dimension,
			# rather than crashing when they get compared later
			self.templates = {
				label: vector for label, vector in raw_templates.items()
				if len(vector) == self.feature_dim
			}
			dropped = len(raw_templates) - len(self.templates)
			if dropped > 0:
				print(f'Warning: dropped {dropped} incompatible legacy template(s) '
					f'(expected {self.feature_dim}-dim vectors, database was {stored_dim}-dim).')

	def save(self):
		data = {
			'feature_dim': self.feature_dim,
			'templates': self.templates
		}
		with open(self.filepath, 'w') as f:
			json.dump(data, f, indent = 4)

	def get_all(self):
		return self.templates

	def has_label(self, label):
		return label in self.templates

	def add_named_template(self, label, vector):
		# creates a brand new entry under the user's own typed name,
		# only called when the user explicitly opts in to "save as new"
		self.templates[label] = vector.tolist()
		self.save()

	def update_template(self, label, vector, learning_rate = 0.1):
		# blend the new vector into the existing template so it adapts slowly over time
		# instead of overwriting, this keeps the label stable across small variations
		existing = np.array(self.templates[label])
		blended = existing * (1 - learning_rate) + vector * learning_rate
		self.templates[label] = blended.tolist()
		self.save()


class SignalClassifier:
	def __init__(self, database, similarity_strategy = None, threshold = 0.85):
		self.database = database
		self.similarity_strategy = similarity_strategy or EuclideanSimilarity()
		self.threshold = threshold

	def find_best_match(self, vector):
		# read-only lookup, used both right after a recording stops and
		# continuously while passively listening
		best_label = None
		best_score = 0.0
		for label, template_vector in self.database.get_all().items():
			template_array = np.array(template_vector)
			if template_array.shape != vector.shape:
				# extra safety net in case a mismatched vector slips through database.load()
				continue
			score = self.similarity_strategy.compare(vector, template_array)
			if score > best_score:
				best_score = score
				best_label = label

		if best_label is not None and best_score >= self.threshold:
			return best_label, best_score
		return None, best_score

	def confirm_label(self, vector, typed_label, create_if_missing = False):
		# called when the user types a label and clicks Save
		# returns a dict describing what happened, so the GUI can show a clear message
		if self.database.has_label(typed_label):
			# the typed label already exists, reinforce it with this new sample
			self.database.update_template(typed_label, vector)
			return {'status': 'matched', 'label': typed_label}

		if create_if_missing:
			# user explicitly opted in to teach the system a brand new signal
			self.database.add_named_template(typed_label, vector)
			return {'status': 'created', 'label': typed_label}

		# typed label does not exist and the user did not opt in to create it,
		# this is a safe "just checking" lookup, nothing is saved
		return {'status': 'not_found', 'label': None}

	def set_threshold(self, value):
		self.threshold = value

class VoiceRecorder:
	def __init__(self, gui_queue, sample_rate = 44100, chunk_size = 2048):
		self.gui_queue = gui_queue
		self.sample_rate = sample_rate
		self.chunk_size = chunk_size
		self.recording = False
		self.listening = False
		self.listen_thread = None
		self.pending_vector = None  # the feature vector waiting to be labeled after stop

		self.fft_processor = FFTProcessor(sample_rate, chunk_size)
		self.feature_extractor = FeatureExtractor(sample_rate)
		self.database = SignalDatabase(feature_dim = self.feature_extractor.n_mfcc)
		self.classifier = SignalClassifier(self.database)

	# passive listening mode
	def start_listening(self):
		if self.listening or self.recording:
			return
		self.listening = True
		self.listen_thread = threading.Thread(target = self.listen, daemon = True)
		self.listen_thread.start()

	def stop_listening(self):
		self.listening = False
		if self.listen_thread is not None:
			self.listen_thread.join(timeout = 1.0)
			self.listen_thread = None

	def listen(self):
		audio = pyaudio.PyAudio()
		stream = audio.open(format = pyaudio.paInt16,
							channels = 1,
							rate = self.sample_rate,
							input = True,
							frames_per_buffer = self.chunk_size)

		while self.listening and not self.recording:
			data = stream.read(self.chunk_size, exception_on_overflow = False)
			samples = np.frombuffer(data, dtype = np.int16)

			magnitude, freqs = self.fft_processor.process(samples)
			features = self.feature_extractor.extract(samples, magnitude, freqs)

			if features['total_energy'] > 0:
				label, score = self.classifier.find_best_match(features['vector'])
			else:
				label, score = None, 0.0

			self.gui_queue.put({
				'type': 'listen_update',
				'magnitude': magnitude,
				'freqs': freqs,
				'dominant_freq': features['dominant_freq'],
				'label': label,
				'confidence': score,
				'has_sound': features['total_energy'] > 0
			})

		stream.stop_stream()
		stream.close()
		audio.terminate()

	# active recording mode
	def start(self):
		self.stop_listening()
		self.recording = True
		self.pending_vector = None
		threading.Thread(target = self.record, daemon = True).start()

	def stop(self):
		self.recording = False

	def submit_label(self, typed_text, create_if_missing = False):
		if self.pending_vector is None:
			return {'status': 'no_recording', 'label': None}
		typed_text = typed_text.strip()
		if not typed_text:
			return {'status': 'empty', 'label': None}
		return self.classifier.confirm_label(self.pending_vector, typed_text, create_if_missing)

	def record(self):
		audio = pyaudio.PyAudio()
		stream = audio.open(format = pyaudio.paInt16,
							channels = 1,
							rate = self.sample_rate,
							input = True,
							frames_per_buffer = self.chunk_size)
		frames = []
		session_vectors = []  # collects one MFCC vector per non-silent chunk during this recording
		start = time.time()

		while self.recording:
			data = stream.read(self.chunk_size, exception_on_overflow = False)
			frames.append(data)

			# decode once, reused by both the FFT (for display) and MFCC (for the fingerprint)
			samples = np.frombuffer(data, dtype = np.int16)

			# live analysis, this drives the spectrum plot and dominant frequency readout only,
			# no classification happens yet, that's deferred until the recording is stopped
			magnitude, freqs = self.fft_processor.process(samples)
			features = self.feature_extractor.extract(samples, magnitude, freqs)
			if features['total_energy'] > 0:
				session_vectors.append(features['vector'])

			passed = time.time() - start
			secs = passed % 60
			mins = passed // 60
			hours = passed // 60

			self.gui_queue.put({
				'type': 'update',
				'timer': f'{int(hours):02d}:{int(mins):02d}:{int(secs):02d}',
				'magnitude': magnitude,
				'freqs': freqs,
				'dominant_freq': features['dominant_freq']
			})

		stream.stop_stream()
		stream.close()

		exists = True
		i = 1
		while exists:
			if os.path.exists(f'recording{i}.wav'):
				i += 1
			else:
				exists = False
		sound_file = wave.open(f'recording{i}.wav', 'wb')
		sound_file.setnchannels(1)
		sound_file.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
		sound_file.setframerate(self.sample_rate)
		sound_file.writeframes(b''.join(frames))
		sound_file.close()
		audio.terminate()

		if session_vectors:
			aggregate_vector = np.mean(np.array(session_vectors), axis = 0)
			label, score = self.classifier.find_best_match(aggregate_vector)
			self.pending_vector = aggregate_vector
		else:
			label, score = None, 0.0
			self.pending_vector = None

		self.gui_queue.put({
			'type': 'classified',
			'filename': f'recording{i}.wav',
			'label': label,
			'confidence': score
		})

		self.start_listening()


class GUI:
	def __init__(self):
		self.root = tk.Tk()
		self.root.title('Rocky Translator')
		self.root.resizable(True, True)

		self.gui_queue = queue.Queue()
		self.recorder = VoiceRecorder(self.gui_queue)
		self.recording = False
		self.active_popup = None  # tracks the open labeling popup, if any

		self._build_widgets()
		self._poll_queue()

		self.recorder.start_listening()

		self.root.mainloop()

	def _build_widgets(self):
		self.button = tk.Button(self.root, text = 'Record', font = ('Arial', 30, 'bold'),
								command = self.click_handler)
		self.button.pack()

		self.label = tk.Label(self.root, text = 'Listening...')
		self.label.pack()

		# info panel: dominant freq + detected signal + confidence + learned count
		info_frame = tk.Frame(self.root)
		info_frame.pack(pady = 10)

		self.freq_label = tk.Label(info_frame, text = 'Dominant Frequency: -- Hz', font = ('Arial', 12))
		self.freq_label.grid(row = 0, column = 0, sticky = 'w', padx = 10)

		self.signal_label = tk.Label(info_frame, text = 'Detected Signal: --', font = ('Arial', 12, 'bold'))
		self.signal_label.grid(row = 1, column = 0, sticky = 'w', padx = 10)

		self.confidence_label = tk.Label(info_frame, text = 'Confidence: --', font = ('Arial', 12))
		self.confidence_label.grid(row = 2, column = 0, sticky = 'w', padx = 10)

		self.count_label = tk.Label(info_frame, text = f'Learned Signals: {len(self.recorder.database.get_all())}', font = ('Arial', 12))
		self.count_label.grid(row = 3, column = 0, sticky = 'w', padx = 10)

		# live spectrum plot
		self.figure = Figure(figsize = (6, 3), dpi = 100)
		self.ax = self.figure.add_subplot(111)
		self.ax.set_xlabel('Frequency (Hz)')
		self.ax.set_ylabel('Magnitude')
		self.ax.set_xlim(0, 5000)  # most useful signal content is well under 5kHz
		self.line, = self.ax.plot([], [])

		self.canvas = FigureCanvasTkAgg(self.figure, master = self.root)
		self.canvas.get_tk_widget().pack(fill = tk.BOTH, expand = True)

	def click_handler(self):
		if self.recording:
			self.recording = False
			self.recorder.stop()
			self.button.config(fg = 'black')
			self.signal_label.config(text = 'Detected Signal: (analyzing...)')
			self.confidence_label.config(text = 'Confidence: --')
		else:
			self._close_popup()
			self.recording = True
			self.recorder.start()
			self.button.config(fg = 'red')
			self.label.config(text = '00:00:00')
			self.signal_label.config(text = 'Detected Signal: (recording...)')
			self.confidence_label.config(text = 'Confidence: --')

	def _close_popup(self):
		if self.active_popup is not None:
			self.active_popup.destroy()
			self.active_popup = None

	def _open_label_popup(self, label, confidence):
		self._close_popup()

		popup = tk.Toplevel(self.root)
		popup.title('Label this signal')
		popup.resizable(False, False)
		popup.protocol('WM_DELETE_WINDOW', self._close_popup)
		self.active_popup = popup

		if label is not None:
			result_text = f'Detected Signal: {label}  ({confidence * 100:.1f}% confidence)'
		else:
			result_text = f'Detected Signal: N/A  (best match {confidence * 100:.1f}%)'

		tk.Label(popup, text = result_text, font = ('Arial', 12, 'bold')).pack(padx = 15, pady = (15, 5))

		tk.Label(popup, text = 'Type a label for this signal:', font = ('Arial', 11)).pack(padx = 15, pady = (5, 0))

		entry = tk.Entry(popup, font = ('Arial', 11), width = 30)
		entry.pack(padx = 15, pady = 5)
		entry.focus_set()

		create_var = tk.BooleanVar(value = False)
		tk.Checkbutton(popup, text = 'Save as new signal if not found', variable = create_var).pack(padx = 15, anchor = 'w')

		status_label = tk.Label(popup, text = '', font = ('Arial', 10), fg = 'gray')
		status_label.pack(padx = 15, pady = 5)

		def on_save():
			result = self.recorder.submit_label(entry.get(), create_var.get())
			if result['status'] == 'empty':
				status_label.config(text = 'Type a label before saving.', fg = 'red')
				return
			elif result['status'] == 'matched':
				status_label.config(text = f"Matched existing signal \"{result['label']}\", reinforced.", fg = 'green')
			elif result['status'] == 'created':
				status_label.config(text = f"Saved as new signal \"{result['label']}\".", fg = 'green')
			elif result['status'] == 'not_found':
				status_label.config(text = 'N/A - no matching signal found. Nothing was saved.', fg = 'orange')
				return  

			self.count_label.config(text = f'Learned Signals: {len(self.recorder.database.get_all())}')
			popup.after(800, self._close_popup)  # brief pause so the user can read the confirmation

		def on_cancel():
			self._close_popup()

		button_row = tk.Frame(popup)
		button_row.pack(pady = (5, 15))
		tk.Button(button_row, text = 'Save', command = on_save, width = 10).grid(row = 0, column = 0, padx = 5)
		tk.Button(button_row, text = 'Cancel', command = on_cancel, width = 10).grid(row = 0, column = 1, padx = 5)

	def _poll_queue(self):
		try:
			while True:
				msg = self.gui_queue.get_nowait()
				self._handle_message(msg)
		except queue.Empty:
			pass
		self.root.after(30, self._poll_queue)

	def _handle_message(self, msg):
		if msg['type'] == 'update':
			self.label.config(text = msg['timer'])
			self.freq_label.config(text = f"Dominant Frequency: {msg['dominant_freq']:.1f} Hz")
			self.line.set_data(msg['freqs'], msg['magnitude'])
			self.ax.set_ylim(0, max(np.max(msg['magnitude']), 1000))
			self.canvas.draw_idle()

		elif msg['type'] == 'listen_update':
			self.label.config(text = 'Listening...')
			self.freq_label.config(text = f"Dominant Frequency: {msg['dominant_freq']:.1f} Hz")
			self.line.set_data(msg['freqs'], msg['magnitude'])
			self.ax.set_ylim(0, max(np.max(msg['magnitude']), 1000))
			self.canvas.draw_idle()

			if not msg['has_sound']:
				self.signal_label.config(text = 'Detected Signal: (silence)')
				self.confidence_label.config(text = 'Confidence: --')
			elif msg['label'] is not None:
				self.signal_label.config(text = f"Detected Signal: {msg['label']}")
				self.confidence_label.config(text = f"Confidence: {msg['confidence'] * 100:.1f}%")
			else:
				self.signal_label.config(text = 'Detected Signal: N/A')
				self.confidence_label.config(text = f"Confidence: {msg['confidence'] * 100:.1f}%")

		elif msg['type'] == 'classified':
			print(f"Saved recording as {msg['filename']}")
			if msg['label'] is not None:
				self.signal_label.config(text = f"Detected Signal: {msg['label']}")
			else:
				self.signal_label.config(text = 'Detected Signal: N/A')
			self.confidence_label.config(text = f"Confidence: {msg['confidence'] * 100:.1f}%")

			if self.recorder.pending_vector is not None:
				self._open_label_popup(msg['label'], msg['confidence'])


if __name__ == '__main__':
	GUI()