form Export filtered-autocorrelation pitch track
    sentence Sound_file
    sentence Output_csv
    real Pitch_floor_Hz 75
    real Pitch_ceiling_Hz 250
    real Time_step_seconds 0.01
endform

Read from file: sound_file$
To Pitch (filtered autocorrelation): time_step_seconds, pitch_floor_Hz, pitch_ceiling_Hz, 15, "no", 0.03, 0.09, 0.50, 0.055, 0.35, 0.14
number_of_frames = Get number of frames
writeFileLine: output_csv$, "time_s,f0_hz"
for frame from 1 to number_of_frames
    time_s = Get time from frame number: frame
    f0_hz = Get value in frame: frame, "Hertz"
    if f0_hz > 0
        appendFileLine: output_csv$, fixed$(time_s, 3), ",", fixed$(f0_hz, 2)
    else
        appendFileLine: output_csv$, fixed$(time_s, 3), ","
    endif
endfor

