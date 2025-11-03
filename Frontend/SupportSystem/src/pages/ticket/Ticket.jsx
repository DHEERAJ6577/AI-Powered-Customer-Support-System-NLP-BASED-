import { useState, useEffect } from "react";

export default function Ticket() {
  const [tickets, setTickets] = useState([]);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const token = localStorage.getItem("token");

  // Redirect if not logged in (optional)
  useEffect(() => {
    if (!token) {
      alert("You must be logged in to access tickets!");
      // You can redirect to login page if using react-router
      // navigate("/login");
    }
  }, [token]);

  // Fetch tickets for logged-in user
  const fetchTickets = async () => {
    try {
      const res = await fetch("http://127.0.0.1:8000/api/tickets/", {
        headers: { Authorization: `Token ${token}` },
      });

      const contentType = res.headers.get("content-type");
      if (contentType && contentType.includes("application/json")) {
        const data = await res.json();
        setTickets(data);
      } else {
        console.error("Unexpected response:", await res.text());
      }
    } catch (err) {
      console.error("Error fetching tickets:", err);
    }
  };

  useEffect(() => {
    fetchTickets();
  }, []);

  // Submit new ticket
  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!title || !description) return;

    setLoading(true);
    setError(null);

    try {
      const res = await fetch("http://127.0.0.1:8000/api/tickets/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Token ${token}`,
        },
        body: JSON.stringify({ title, description }),
      });

      const contentType = res.headers.get("content-type");

      if (res.ok && contentType && contentType.includes("application/json")) {
        const data = await res.json();
        console.log("Ticket created:", data);
        setTitle("");
        setDescription("");
        fetchTickets();
      } else {
        const text = await res.text();
        console.error("Ticket creation failed:", text);
        setError("Failed to create ticket. Please try again.");
      }
    } catch (err) {
      console.error("Error creating ticket:", err);
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <h1>AI-Powered Customer Support</h1>

      {/* Ticket Form */}
      <form onSubmit={handleSubmit} className="ticket-form">
        <input
          type="text"
          placeholder="Enter ticket title"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          required
        />
        <textarea
          placeholder="Enter ticket description"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          required
        ></textarea>
        <button type="submit" disabled={loading}>
          {loading ? "Generating Solution..." : "Submit Ticket"}
        </button>
      </form>

      {error && <p style={{ color: "red" }}>{error}</p>}

      {/* Ticket List */}
      <div className="ticket-list">
        <h2>All Tickets</h2>
        {tickets.length === 0 ? (
          <p>No tickets yet.</p>
        ) : (
          tickets.map((ticket) => (
            <div key={ticket.id} className="ticket">
              <h3>{ticket.title}</h3>
              <p>{ticket.description}</p>
              <p>
                <strong>Status:</strong> {ticket.status} |{" "}
                <strong>Category:</strong> {ticket.category} |{" "}
                <strong>Priority:</strong> {ticket.priority}
              </p>
              {ticket.solution && (
                <div className="solution">
                  <strong>AI Solution:</strong>
                  <p>{ticket.solution}</p>
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
