# The tracking camera's view: a window of the frame, and the pan and tilt a
# camera on a mount at the same place would need to look at its centre.
std_msgs/Header header

# Window centre and size, image pixels.
float64 center_x
float64 center_y
float64 width
float64 height

# Frame width / window width.
float64 zoom

# Id of the track being followed; -1 while searching.
int32 target_id

# Radians, in the camera's optical frame: pan positive to the right, tilt positive down.
float64 pan
float64 tilt
