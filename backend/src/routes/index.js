const express = require('express');
const router = express.Router();

router.get('/health', (req, res) => {
  res.status(200).json({ status: 'ok', timestamp: new Date() });
});

// Placeholder for other routes
// const authRoutes = require('./auth.routes');
// router.use('/auth', authRoutes);

module.exports = router;
