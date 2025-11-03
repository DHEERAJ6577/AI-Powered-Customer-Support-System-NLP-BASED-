import { Link } from "react-router-dom";

export default function Dashboard() {
  return (
    <div className="container">
      <h1>Dashboard</h1>
      <Link to="/tickets">
        <button style={{ padding: "10px 20px", marginTop: "20px", cursor: "pointer" }}>
          Create / View Tickets
        </button>
      </Link>
    </div>
  );
}
