import "./App.css";
import Ticket from "./pages/ticket/Ticket";
import { BrowserRouter as Router, Routes, Route, Link } from "react-router-dom";
import Signup from "./pages/signup/Signup";
import Login from "./pages/login/Login";
import Dashboard from "./pages/dashboard/Dashboard";

function App() {
  return (
    <Router>
      <div style={{display:"flex",gap:"2px"}}>
      <nav style={{ marginBottom: "20px" }}>
        <Link to="/signup" style={{ marginRight: "10px" }}>Signup</Link>
        <Link to="/login">Login</Link>
      </nav>
      <main>
        <div>
          <img src="" alt="boy img" />
          <div>
            <h1>ai powered customer support system</h1>
          </div>
        </div>
      </main>
      </div>

      <Routes>
        <Route path="/signup" element={<Signup />} />
        <Route path="/login" element={<Login />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/tickets" element={<Ticket />} />
      </Routes>
    </Router>
  )
}

export default App;
