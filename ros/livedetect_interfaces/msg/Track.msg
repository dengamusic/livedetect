# One confirmed track, in image pixels.
# detection.id is the track id; detection.bbox the box; detection.results[0]
# the label and the score of the last detection matched to it.
vision_msgs/Detection2D detection

# Image-plane velocity, pixels per second (z is unused).
geometry_msgs/Vector3 velocity

# Detections matched to this track so far.
uint32 hits

# True while the position is predicted, not observed in this frame.
bool coasting
