import librosa
import librosa.display
import IPython
import IPython.display as ipd
import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

ipd.Audio(audio_data)
plt.figure(figsize=(14, 5))
librosa.display.waveshow(y, sr=sr)

y_harmonic, y_percussive = librosa.effects.hpss(y)
plt.figure(figsize=(15, 5))
librosa.display.waveshow(y_harmonic, sr=sr, alpha=0.25)
librosa.display.waveshow(y_percussive, sr=sr, color='r', alpha=0.5)
plt.title('Harmonic + Percussive')
ipd.Audio(data=y_harmonic, rate=sr)
tempo, beat_frames = librosa.beat.beat_track(y=y_percussive,sr=sr)
print('Detected Tempo: '+ str(tempo) + ' beats/min')
beat_times = librosa.frames_to_time(beat_frames, sr=sr)
beat_time_diff=np.ediff1d(beat_times)
beat_nums = np.arange(1, np.size(beat_times))

fig, ax = plt.subplots()
fig.set_size_inches(15, 5)
ax.set_ylabel("Time difference (s)")
ax.set_xlabel("Beats")
g=sns.barplot((beat_nums, beat_time_diff), palette="BuGn_d",ax=ax)
g=g.set(xticklabels=[])

y_harmonic_stft = librosa.stft(y_harmonic)

y_harmonic_stft_db = librosa.amplitude_to_db(abs(y_harmonic_stft))
plt.figure(figsize=(14, 5))
librosa.display.specshow(y_harmonic_stft_db, sr=sr, x_axis='time', y_axis='log')
plt.colorbar()

chromagram = librosa.feature.chroma_stft(S=y_harmonic_stft)
plt.figure(figsize=(15, 5))
librosa.display.specshow(chromagram, x_axis='time', y_axis='chroma', cmap='coolwarm')

mfccs = librosa.feature.mfcc(y=y_harmonic, sr=sr, n_mfcc=20)
plt.figure(figsize=(15, 5))
librosa.display.specshow(mfccs, x_axis='time')
plt.colorbar()
plt.title('MFCC')

spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
plt.figure(figsize=(12, 4))
frames = range(len(spectral_centroids))
t = librosa.frames_to_time(frames)
def normalize(x, axis=0):
    return sklearn.preprocessing.minmax_scale(x, axis=axis)
librosa.display.waveshow(y, sr=sr, alpha=0.4)
plt.plot(t, normalize(spectral_centroids), color='b')

spectral_rolloff = librosa.feature.spectral_rolloff(y=y+0.01, sr=sr)[0]
plt.figure(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr, alpha=0.4)
plt.plot(t, normalize(spectral_rolloff), color='r')

spectral_bandwidth_2 = librosa.feature.spectral_bandwidth(y=y+0.01, sr=sr)[0]
spectral_bandwidth_3 = librosa.feature.spectral_bandwidth(y=y+0.01, sr=sr, p=3)[0]
spectral_bandwidth_4 = librosa.feature.spectral_bandwidth(y=y+0.01, sr=sr, p=4)[0]
plt.figure(figsize=(15, 9))
librosa.display.waveshow(y, sr=sr, alpha=0.4)
plt.plot(t, normalize(spectral_bandwidth_2), color='r')
plt.plot(t, normalize(spectral_bandwidth_3), color='g')
plt.plot(t, normalize(spectral_bandwidth_4), color='y')
plt.legend(('p = 2', 'p = 3', 'p = 4'))

zrate = librosa.feature.zero_crossing_rate(y_harmonic)
plt.figure(figsize=(14,5))
plt.semilogy(zrate.T, label='Fraction')
plt.ylabel('Fraction per Frame')
plt.xticks([])
plt.xlim([0, spectral_rolloff.shape[-1]])
plt.legend()

print("Обрезка тишины в начале и конце трека")
y_trimmed, index = librosa.effects.trim(y, top_db=20, frame_length=512, hop_length=64)
print(f"Длительность до обрезки: {len(y)/sr:.2f} секунд")
print(f"Длительность после обрезки: {len(y_trimmed)/sr:.2f} секунд")

plt.figure(figsize=(14, 8))
plt.subplot(2, 1, 1)
librosa.display.waveshow(y, sr=sr)
plt.title('До обрезки тишины')

plt.subplot(2, 1, 2)
librosa.display.waveshow(y_trimmed, sr=sr)
plt.title('После обрезки тишины')
plt.tight_layout()
plt.show()

print("Аудио после обрезки тишины:")
ipd.Audio(data=y_trimmed, rate=sr)

print("Разделение на гармонические и ударные компоненты")
y_trimmed_harmonic, y_trimmed_percussive = librosa.effects.hpss(y_trimmed)

plt.figure(figsize=(15, 5))
librosa.display.waveshow(y_trimmed_harmonic, sr=sr, alpha=0.25, label='Гармоническая часть')
librosa.display.waveshow(y_trimmed_percussive, sr=sr, color='r', alpha=0.5, label='Ударная часть')
plt.title('Harmonic + Percussive (после обрезки)')
plt.legend()
plt.show()

print("Тональный спектроид (Tonnetz)")

chroma_tonnetz = librosa.feature.chroma_cqt(y=y_trimmed_harmonic, sr=sr)

tonnetz = librosa.feature.tonnetz(chroma=chroma_tonnetz, sr=sr)

plt.figure(figsize=(15, 10))

plt.subplot(2, 1, 1)
librosa.display.specshow(chroma_tonnetz, x_axis='time', y_axis='chroma', cmap='coolwarm')
plt.colorbar()
plt.title('Хромаграмма для Tonnetz')

plt.subplot(2, 1, 2)
librosa.display.specshow(tonnetz, x_axis='time', cmap='coolwarm')
plt.colorbar()
plt.title('Тональный спектроид (Tonnetz)')
plt.tight_layout()
plt.show()

print("Темпограмма трека")

if isinstance(tempo, np.ndarray):
    tempo_value = tempo[0]
else:
    tempo_value = tempo

print(f"Основной темп: {tempo_value:.1f} BPM")

tempogram = librosa.feature.tempogram(y=y_trimmed, sr=sr, win_length=128)

plt.figure(figsize=(15, 6))
librosa.display.specshow(tempogram, x_axis='time', y_axis='tempo', cmap='magma')
plt.colorbar()
plt.title(f'Темпограмма трека "Skyfall"\nОсновной темп: {tempo_value:.1f} BPM')
plt.show()

print("Обнаружение музыкальных событий")

onset_frames = librosa.onset.onset_detect(y=y_trimmed, sr=sr, delta=0.1, wait=1)
onset_times = librosa.frames_to_time(onset_frames, sr=sr)

plt.figure(figsize=(15, 5))
librosa.display.waveshow(y_trimmed, sr=sr, alpha=0.6)
plt.vlines(onset_times[:100], -0.5, 0.5, color='r', alpha=0.8, linestyle='--', label='Начала музыкальных событий')
plt.title('Обнаружение начал музыкальных событий (Onset Detection) - первые 100 событий')
plt.legend()
plt.show()

print(f"Обнаружено {len(onset_times)} музыкальных событий")
print("Первые 10 временных меток событий:")
for i, time in enumerate(onset_times[:10]):
    print(f"  {i+1}: {time:.2f} сек")
