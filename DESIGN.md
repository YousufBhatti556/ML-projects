# Sports Booking & Matchmaking MVP - Design Document

## 1. System Architecture

The system follows a microservices-inspired modular monolith architecture.
- **Client**: Flutter Mobile App (Android & iOS)
- **API Gateway / Backend**: Node.js + Express
- **Database**: PostgreSQL
- **Real-time**: Socket.io (WebSocket)
- **Push Notifications**: Firebase Cloud Messaging (FCM)
- **Payment Gateway**: JazzCash / Easypaisa / Stripe (Abstraction Layer)

### Diagram (Logical)
```
[ Mobile App (Flutter) ] <---> [ Load Balancer (Nginx) ] <---> [ Node.js Backend API ]
       ^                                      |
       | (FCM)                                +---> [ PostgreSQL Database ]
       v                                      |
[ Firebase Cloud Messaging ]                  +---> [ Redis (Optional for Caching/PubSub) ]
                                              |
                                              +---> [ Socket.io (Real-time Chat/Updates) ]
```

## 2. Database Schema (PostgreSQL)

### Users
- `id` (UUID, PK)
- `phone_number` (VARCHAR, Unique, Indexed)
- `full_name` (VARCHAR)
- `city` (VARCHAR, Indexed)
- `role` (ENUM: 'user', 'owner', 'admin')
- `created_at` (TIMESTAMP)

### Arenas
- `id` (UUID, PK)
- `owner_id` (UUID, FK -> Users.id)
- `name` (VARCHAR)
- `city` (VARCHAR, Indexed)
- `location_lat` (FLOAT)
- `location_lng` (FLOAT)
- `address` (TEXT)
- `sports_type` (VARCHAR[]) - e.g., ['cricket', 'futsal', 'badminton']
- `facilities` (JSONB)
- `price_per_hour` (DECIMAL)
- `created_at` (TIMESTAMP)

### Slots
- `id` (UUID, PK)
- `arena_id` (UUID, FK -> Arenas.id)
- `start_time` (TIMESTAMP)
- `end_time` (TIMESTAMP)
- `is_booked` (BOOLEAN, Default: False)
- `locked_until` (TIMESTAMP, Nullable) - For temporary hold during payment
- `price` (DECIMAL) - Can override arena default price

### Bookings
- `id` (UUID, PK)
- `user_id` (UUID, FK -> Users.id)
- `slot_id` (UUID, FK -> Slots.id)
- `status` (ENUM: 'pending', 'confirmed', 'cancelled', 'completed')
- `payment_status` (ENUM: 'pending', 'paid', 'failed', 'refunded')
- `amount_paid` (DECIMAL)
- `transaction_id` (VARCHAR)
- `created_at` (TIMESTAMP)

### Teams
- `id` (UUID, PK)
- `captain_id` (UUID, FK -> Users.id)
- `name` (VARCHAR)
- `city` (VARCHAR, Indexed)
- `sport_type` (VARCHAR)
- `skill_level` (ENUM: 'beginner', 'intermediate', 'advanced')
- `availability` (JSONB) - e.g., { "weekdays": ["18:00-22:00"], "weekends": ["all"] }
- `created_at` (TIMESTAMP)

### Matches (Matchmaking)
- `id` (UUID, PK)
- `requesting_team_id` (UUID, FK -> Teams.id)
- `target_team_id` (UUID, FK -> Teams.id, Nullable if open challenge)
- `arena_id` (UUID, FK -> Arenas.id, Nullable)
- `scheduled_time` (TIMESTAMP)
- `status` (ENUM: 'pending', 'accepted', 'rejected', 'completed')
- `created_at` (TIMESTAMP)

### Messages (Chat)
- `id` (UUID, PK)
- `match_id` (UUID, FK -> Matches.id, Nullable) - Group chat for match
- `sender_id` (UUID, FK -> Users.id)
- `content` (TEXT)
- `sent_at` (TIMESTAMP)

### Payments & Payouts
- `id` (UUID, PK)
- `booking_id` (UUID, FK -> Bookings.id)
- `amount` (DECIMAL)
- `payout_status` (ENUM: 'pending', 'processed')
- `processed_at` (TIMESTAMP, Nullable)

### Tournaments
- `id` (UUID, PK)
- `organizer_id` (UUID, FK -> Users.id)
- `name` (VARCHAR)
- `city` (VARCHAR, Indexed)
- `sport_type` (VARCHAR)
- `start_date` (TIMESTAMP)
- `end_date` (TIMESTAMP)
- `entry_fee` (DECIMAL)
- `prize_pool` (DECIMAL)
- `max_teams` (INT)
- `status` (ENUM: 'open', 'ongoing', 'completed')

## 3. API Structure

### Auth
- `POST /api/auth/login` (Phone number login/OTP)
- `POST /api/auth/verify` (Verify OTP)
- `GET /api/auth/me` (Get current user profile)

### Arenas
- `GET /api/arenas?city=Hyderabad&sport=cricket` (List arenas with filtering)
- `GET /api/arenas/:id` (Get arena details)
- `GET /api/arenas/:id/slots?date=2023-10-27` (Get available slots)

### Bookings
- `POST /api/bookings/lock` (Lock a slot for 10 mins)
- `POST /api/bookings/confirm` (Confirm booking after payment)
- `GET /api/bookings/my` (Get user bookings)

### Teams & Matchmaking
- `GET /api/teams?city=Hyderabad` (List teams)
- `POST /api/teams` (Create a team)
- `POST /api/matches/request` (Request a match)
- `PUT /api/matches/:id/respond` (Accept/Reject match)

### Chat
- `GET /api/chat/:matchId/messages` (Get history)
- Socket.io events: `join_room`, `send_message`, `receive_message`

## 4. Folder Structure (Backend)

```
backend/
├── src/
│   ├── config/         # DB connection, env vars
│   ├── controllers/    # Route handlers
│   ├── middlewares/    # Auth, Validation, Error handling
│   ├── models/         # Sequelize/TypeORM models or SQL schemas
│   ├── routes/         # Express routes definitions
│   ├── services/       # Business logic (Payment, Notification)
│   ├── utils/          # Helpers
│   ├── app.js          # App setup
│   └── server.js       # Entry point
├── .env
├── package.json
└── schema.sql          # Database schema script
```

## 5. Mobile App Module Structure (Flutter)

```
mobile/
├── lib/
│   ├── core/
│   │   ├── constants/
│   │   ├── network/      # Dio/Http client
│   │   ├── theme/
│   │   └── utils/
│   ├── features/
│   │   ├── auth/         # Login, OTP screens
│   │   ├── arena/        # Arena listing, details, slot selection
│   │   ├── booking/      # Payment, Confirmation
│   │   ├── team/         # Team creation, discovery
│   │   ├── chat/         # Chat screens
│   │   └── profile/      # User profile
│   ├── shared/           # Reusable widgets
│   └── main.dart
├── pubspec.yaml
└── assets/
```

## 6. Deployment Architecture
- **Provider**: DigitalOcean / Render / Railway
- **Containerization**: Docker (Optional but recommended)
- **CI/CD**: GitHub Actions
- **Process Manager**: PM2 for Node.js

## 7. Booking & Payout Flow

1. **Discovery**: User searches for arenas in their city.
2. **Selection**: User selects an arena and views available slots.
3. **Locking**: User taps "Book". System locks the slot for 10-15 minutes (`locked_until`).
   - If another user tries to book, system checks `is_booked` OR `locked_until > now()`.
4. **Payment**: User proceeds to payment (JazzCash/Card).
   - Mobile app integrates with Payment SDK/WebView.
   - On success, Payment Gateway calls Webhook OR App sends success confirmation to Backend.
5. **Confirmation**:
   - Backend verifies payment.
   - Updates Booking `status='confirmed'`, `payment_status='paid'`.
   - Updates Slot `is_booked=true`.
   - Sends Notification (FCM) to User and Arena Owner.
6. **Payout**:
   - Admin dashboard shows total earnings per arena.
   - Scheduled job or manual trigger processes payouts to Arena Owners (e.g., weekly settlement).
