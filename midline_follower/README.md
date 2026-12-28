# Midline Follower

A ROS2 node that drives a simulated Formula Student car around a track in the [Formula Student Driverless Simulator](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator) (FSDS).

It uses the cone positions and car position that the simulator provides, not detections from the network in `pointpillars/`. Connecting the two is the next step.

## How it works

1. **Order the cones.** Start at the cone closest to the car, then keep jumping to the nearest unused one. Blue and yellow are done separately.
2. **Build the midline.** Fill in points every 25 cm along both edges, then take the midpoint between each blue point and its nearest yellow point.
3. **Steer.** Pure pursuit: aim at a point on the midline a few meters ahead. The faster the car goes, the farther ahead it aims.
4. **Control speed.** Slow down in proportion to how hard the car is steering.

## Running it

You need ROS2 (I used Jazzy), FSDS and its ROS2 bridge. With the simulator and bridge running:

```
python3 midline_follower.py
```

Settings can be changed when you start it:

```
python3 midline_follower.py --ros-args -p target_speed:=6.0 -p min_speed:=3.0
```

### FSDS 2.2.0 needs a small fix

The 2.2.0 bridge sends the track once at startup and does not save it, so a node that starts later never gets the cones. Newer FSDS code fixes this. On 2.2.0, change this line in `airsim_ros_wrapper.cpp` and rebuild the bridge:

```cpp
track_pub = nh_->create_publisher<fs_msgs::msg::Track>("testing_only/track", rclcpp::QoS(10).transient_local());
```

## Limitations

- It needs every cone before it starts, so it cannot drive a track it has not seen.
- Cone ordering always picks the nearest cone, so it can jump across if two parts of the track are very close together.
