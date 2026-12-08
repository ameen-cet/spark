# Examples

Answers of the released SPARK-360M models to openly licensed clips.[^cherry] Multiple-choice questions are asked as in the benchmarks: the question, then lettered options. The answers are the models' greedy outputs, copied unedited from `outputs.json`, which `run_examples.py` regenerates.

Try your own audio with `infer.py` (see the main README).

## Speech recognition

Audio: [`speech_librispeech_1089-134686-0000.flac`](audio/speech_librispeech_1089-134686-0000.flac)  
Question: *Write down exactly what the speaker says in this recording.*  
Expected: HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick peppered flour fattened sauce |
| SPARK-360M stage 1 (ASR only) | he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick peppered flour fattened sauce |

## Spoken-content understanding

Audio: [`speech_librispeech_1089-134686-0000.flac`](audio/speech_librispeech_1089-134686-0000.flac)  
Question: *What food does the speaker mention?*  
Options: A. Fish soup, B. Stew with turnips and carrots, C. Roast chicken, D. Fruit salad  
Expected: Stew with turnips and carrots

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | B. Stew with turnips and carrots |
| SPARK-360M single-stage | B. Stew with turnips and carrots |

Audio: [`speech_librispeech_1089-134686-0000.flac`](audio/speech_librispeech_1089-134686-0000.flac)  
Question: *What is the speaker hoping for?*  
Expected: Stew for dinner

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | A stew for dinner. |

## Speaker attributes

Audio: [`speech_librispeech_1089-134686-0000.flac`](audio/speech_librispeech_1089-134686-0000.flac)  
Question: *What is the gender of the speaker?*  
Options: A. Male, B. Female  
Expected: Male

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | A. Male |

## Emotion recognition

Audio: [`emotion_cremad_angry.wav`](audio/emotion_cremad_angry.wav)  
Question: *What emotion does the speaker express?*  
Options: A. Happy, B. Sad, C. Angry, D. Neutral  
Expected: Angry

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | C. Angry |

Audio: [`emotion_cremad_happy.wav`](audio/emotion_cremad_happy.wav)  
Question: *What emotion does the speaker express?*  
Options: A. Happy, B. Sad, C. Angry, D. Neutral  
Expected: Happy

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | A. Happy |
| SPARK-360M single-stage | A. Happy |

Audio: [`emotion_cremad_sad.wav`](audio/emotion_cremad_sad.wav)  
Question: *What emotion does the speaker express?*  
Options: A. Happy, B. Sad, C. Angry, D. Neutral  
Expected: Sad

| Model | Answer |
|---|---|
| SPARK-360M single-stage | B. Sad |

## Sound description (open-ended)

Audio: [`sound_esc50_church_bells_1-13571-A-46.wav`](audio/sound_esc50_church_bells_1-13571-A-46.wav)  
Question: *What main event is happening in the audio?*  
Expected: Church bells ringing

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | A church bell is ringing, indicating a timekeeping or ceremonial function. |

Audio: [`sound_esc50_rain_1-17367-A-10.wav`](audio/sound_esc50_rain_1-17367-A-10.wav)  
Question: *What sounds can be heard in the background?*  
Expected: Rain

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | The sound of rain falling, possibly accompanied by thunder or wind. |

## Instrument recognition

Audio: [`music_nsynth_guitar_acoustic_010-066-100.wav`](audio/music_nsynth_guitar_acoustic_010-066-100.wav)  
Question: *Which instrument is being played?*  
Options: A. Acoustic guitar, B. Flute, C. Piano, D. Violin  
Expected: Acoustic guitar

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | A. Acoustic guitar |

Audio: [`music_nsynth_flute_acoustic_002-077-100.wav`](audio/music_nsynth_flute_acoustic_002-077-100.wav)  
Question: *Which instrument is being played?*  
Options: A. Acoustic guitar, B. Flute, C. Piano, D. Violin  
Expected: Flute

| Model | Answer |
|---|---|
| SPARK-360M stage 2 (S1-deep) | B. Flute |

## Audio sources

| File | Source | Licence |
|---|---|---|
| `speech_librispeech_*` | LibriSpeech test-clean (Panayotov et al., 2015; LibriVox public-domain audiobooks) | CC BY 4.0 |
| `emotion_cremad_*` | CREMA-D (Cao et al., 2014), test clips, 48 kHz copies from the HEAR 2021 benchmark | Open Database License 1.0 / Database Contents License 1.0 |
| `sound_esc50_*` | ESC-50 (Piczak, 2015); the clip ID is in the file name; recordings from Freesound | CC BY-NC 3.0 |
| `music_nsynth_*` | NSynth test set (Engel et al., 2017); the note ID is in the file name | CC BY 4.0 |

The clips are included for non-commercial demonstration only. LibriSpeech test-clean is not in the training data. CREMA-D and FreeSound (the source of ESC-50) are training sources, so these clips may have been heard in training. NSynth is not a training source.

[^cherry]: **These examples are cherry-picked.** We ran the models on 39 clip–question pairs (including other prompt wordings) and show only correct answers. The models also give wrong or empty answers: on short sound-event clips (ESC-50) both models often gave the same multiple-choice answer whatever the clip, so we do not show sound multiple-choice answers even when they happen to be correct; the single-stage model often returns an empty answer to open questions and to transcription requests. For accuracy, see the benchmark results and per-item predictions in `logs/`.
