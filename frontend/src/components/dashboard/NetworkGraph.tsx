"use client";

import React, { useEffect, useState, useRef } from "react";
import dynamic from "next/dynamic";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });

// Dummy data representing a propagation matrix
const initData = {
  nodes: [
    { id: "node1", label: "Account", username: "suspicious_bot01", val: 1.5, color: "#ef4444" },
    { id: "node2", label: "Post", val: 3, color: "#3b82f6" },
    { id: "node3", label: "Account", username: "real_user99", val: 1.5, color: "#22c55e" },
    { id: "node4", label: "Account", username: "echo_chamber_44", val: 1.5, color: "#ef4444" },
    { id: "node5", label: "Account", username: "bot_farm_x", val: 1.5, color: "#ef4444" },
  ],
  links: [
    { source: "node1", target: "node2", type: "POSTED" },
    { source: "node3", target: "node2", type: "RETWEETED" },
    { source: "node4", target: "node2", type: "RETWEETED" },
    { source: "node5", target: "node2", type: "RETWEETED" },
    { source: "node4", target: "node1", type: "FOLLOWS" },
    { source: "node5", target: "node1", type: "FOLLOWS" },
  ]
};

export const NetworkGraph = ({ data }: { data?: any }) => {
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const containerRef = useRef<HTMLDivElement>(null);

  const graphData = data && data.nodes && data.nodes.length > 0 ? data : initData;

  useEffect(() => {
    if (containerRef.current) {
      setDimensions({
        width: containerRef.current.clientWidth,
        height: containerRef.current.clientHeight,
      });
    }

    const handleResize = () => {
      if (containerRef.current) {
        setDimensions({
          width: containerRef.current.clientWidth,
          height: containerRef.current.clientHeight,
        });
      }
    };

    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  return (
    <div ref={containerRef} className="w-full h-full relative cursor-crosshair">
      {dimensions.width > 0 && (
        <ForceGraph2D
          width={dimensions.width}
          height={dimensions.height}
          graphData={graphData}
          nodeLabel={(node: any) => `${node.label}: ${node.username || node.id}`}
          nodeColor={(node: any) => node.color}
          linkColor={() => "#4b5563"}
          linkDirectionalArrowLength={3.5}
          linkDirectionalArrowRelPos={1}
          backgroundColor="transparent"
          d3VelocityDecay={0.3}
        />
      )}
    </div>
  );
};
