// Step 6 (Muenstermann et al. 2018, "Moment-based order-independent
// transparency"). How much of the light passes from a depth to the camera is a
// function of the depth. Instead of all of its steps, a pixel keeps 5 numbers:
// the sum of -log(1 - alpha), and the averages of z, z^2, z^3 and z^4.

// -1 to 1 where there is something transparent. Logarithmic, because nearby
// distances matter more.
float momentDepth(float z) {
  float near = frame.bounds.x, far = frame.bounds.y;
  return clamp(log(z / near) / log(far / near), 0.0, 1.0) * 2.0 - 1.0;
}
float absorbance(float alpha) { return -log(1.0 - min(alpha, 0.9999)); }
