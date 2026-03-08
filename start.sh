#!/bin/bash
# Kill anything on port 5000 first
lsof -ti:5000 | xargs kill -9 2>/dev/null
sleep 0.5
echo "Starting Kinetic OOH Agent on http://localhost:5000"
python app.py
